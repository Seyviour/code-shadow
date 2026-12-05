import copy
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import load_splits
from .models import backbone
from .rendering import format_code
from .training import Images
from .utils import autocast, read_rows, seed_all, write_json


def paper_models(seeds=(0, 1, 2)):
    return [
        "supervised-resnet10t-seed0",
        "unixcoder-base",
        "simsiam-full-seed0",
        *(
            f"{kind}-seed{seed}"
            for kind in (
                "supervised-resnet18",
                "augmented-resnet18",
                "simsiam-resnet18",
                "unixcoder",
            )
            for seed in seeds
        ),
    ]


@torch.no_grad()
def encode(
    rows, model_dir, *, images=None, device="cpu", batch_size=128, workers=4, size=224
):
    model_dir = Path(model_dir)
    if not (model_dir / "backbone.pt").exists():
        from .text import embed

        return embed(
            [format_code(row["code"]) or row["code"] for row in rows],
            model_dir,
            device,
            min(batch_size, 32),
        )
    model = backbone(weights=model_dir / "backbone.pt").to(device).eval()
    loader = DataLoader(
        Images(rows, images, size=size), batch_size=batch_size, num_workers=workers
    )
    values = []
    for batch, _ in loader:
        with autocast(device):
            features = model(batch.to(device))
        values.append(features.float().cpu())
    return torch.cat(values)


def feature_cache(
    data,
    model_dir,
    path,
    *,
    device="cpu",
    batch_size=128,
    workers=4,
    size=224,
    splits=("train", "valid", "test"),
):
    path = Path(path)
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    rows_by_split = {
        split: read_rows(Path(data) / f"{split}.jsonl") for split in splits
    }
    features = {
        split: (
            encode(
                rows,
                model_dir,
                images=Path(data) / "images",
                device=device,
                batch_size=batch_size,
                workers=workers,
                size=size,
            ),
            torch.tensor([row["label"] for row in rows]),
        )
        for split, rows in rows_by_split.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, path)
    return features


@torch.no_grad()
def rankings(head, values, device):
    head.eval()
    return torch.cat(
        [
            head(batch.to(device))
            .topk(min(5, head[-1].out_features), dim=1)
            .indices.cpu()
            for batch in values.split(1024)
        ]
    )


def accuracy(ranks, labels):
    return {
        "top1": float(ranks[:, 0].eq(labels).float().mean()),
        "top5": float(ranks.eq(labels[:, None]).any(1).float().mean()),
    }


def fit_probe(train, valid, *, epochs=90, batch_size=256, device="cpu"):
    seed_all(0)
    x, y = train
    head = nn.Sequential(
        nn.BatchNorm1d(x.shape[1], affine=False, eps=1e-6),
        nn.Linear(x.shape[1], int(y.max()) + 1),
    ).to(device)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1, momentum=0.9)
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=min(batch_size, len(y)),
        shuffle=True,
        drop_last=True,
    )
    best, selected = -1.0, None
    for epoch in range(epochs):
        head.train()
        optimizer.param_groups[0]["lr"] = (
            0.1 * (1 + math.cos(math.pi * epoch / epochs)) / 2
        )
        for values, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(values.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        score = accuracy(rankings(head, valid[0], device), valid[1])["top1"]
        if score > best:
            best, selected = score, copy.deepcopy(head.state_dict())
    head.load_state_dict(selected)
    return head, best


def evaluate_probe(features, output, *, epochs=90, device="cpu", split="test"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    head, validation = fit_probe(
        features["train"], features["valid"], epochs=epochs, device=device
    )
    ranks = rankings(head, features[split][0], device)
    labels = features[split][1]
    report = {**accuracy(ranks, labels), "valid_top1": validation}
    torch.save(head.cpu().state_dict(), output / "probe.pt")
    torch.save({"labels": labels, "top5": ranks}, output / "predictions.pt")
    write_json(output / "result.json", report)
    return report


def concatenate(first, second):
    return {
        split: (
            torch.cat(
                [F.normalize(values, dim=1), F.normalize(second[split][0], dim=1)],
                dim=1,
            ),
            labels,
        )
        for split, (values, labels) in first.items()
    }


def paired(first, second, labels):
    first_ok, second_ok = first == labels, second == labels
    return {
        "disagreement": float(np.mean(first != second)),
        "first_only_correct": float(np.mean(first_ok & ~second_ok)),
        "second_only_correct": float(np.mean(second_ok & ~first_ok)),
        "different_both_wrong": float(
            np.mean((first != second) & ~first_ok & ~second_ok)
        ),
        "first_errors_covered": float(
            np.sum(~first_ok & second_ok) / max(1, np.sum(~first_ok))
        ),
        "second_errors_covered": float(
            np.sum(first_ok & ~second_ok) / max(1, np.sum(~second_ok))
        ),
    }


def predictions(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return saved["top5"][:, 0].numpy(), saved["labels"].numpy()


def complementarity(results, *, seeds=(0, 1, 2), epochs=90, device="cpu"):
    results = Path(results)
    root = results / "python800"
    output = results / "complementarity"
    source = torch.load(root / "unixcoder-base/features.pt", weights_only=True)
    source_prediction, labels = predictions(root / "unixcoder-base/predictions.pt")
    reports = {}
    for name in (
        "supervised-resnet18-seed0",
        "augmented-resnet18-seed0",
        "simsiam-resnet18-seed0",
        "simsiam-full-seed0",
        "noise",
    ):
        if name == "noise":
            generator = torch.Generator().manual_seed(0)
            other = {
                split: (torch.randn(len(y), 512, generator=generator), y)
                for split, (_, y) in source.items()
            }
        else:
            other = torch.load(root / name / "features.pt", weights_only=True)
        report = evaluate_probe(
            concatenate(source, other), output / name, epochs=epochs, device=device
        )
        if name != "noise":
            shadow_prediction, _ = predictions(root / name / "predictions.pt")
            report["paired"] = paired(source_prediction, shadow_prediction, labels)
        reports[name] = report
    text = {
        seed: predictions(root / f"unixcoder-seed{seed}/predictions.pt")[0]
        for seed in seeds
    }
    visual = {
        seed: predictions(root / f"augmented-resnet18-seed{seed}/predictions.pt")[0]
        for seed in seeds
    }
    within = [
        {"first_seed": a, "second_seed": b, **paired(text[a], text[b], labels)}
        for a in seeds
        for b in seeds
        if a != b
    ]
    crossed = [
        {"text_seed": a, "shadow_seed": b, **paired(text[a], visual[b], labels)}
        for a in seeds
        for b in seeds
    ]
    shared = np.logical_and.reduce([value != labels for value in text.values()])
    write_json(output / "result.json", reports)
    write_json(
        output / "seed_pairs.json",
        {
            "within_unixcoder": within,
            "text_shadow": crossed,
            "all_text_seeds_wrong": int(shared.sum()),
            "shared_errors_covered": {
                seed: float(np.sum(shared & (value == labels)) / max(1, shared.sum()))
                for seed, value in visual.items()
            },
        },
    )


def codecomplex(
    data, models, output, *, device="cpu", batch_size=128, workers=4, size=224
):
    data, models, output = Path(data), Path(models), Path(output)
    splits = load_splits(data)
    rows = splits["train"] + splits["test"]
    train_count = len(splits["train"])
    labels = np.array([row["label"] for row in rows])
    features = {}
    for name in ("unixcoder-base", "supervised-resnet18-seed0", "simsiam-full-seed0"):
        features[name] = encode(
            rows,
            models / name,
            device=device,
            batch_size=batch_size,
            workers=workers,
            size=size,
        )
    for name in ("supervised-resnet18-seed0", "simsiam-full-seed0"):
        features[f"source+{name}"] = torch.cat(
            [
                F.normalize(features["unixcoder-base"], dim=1),
                F.normalize(features[name], dim=1),
            ],
            dim=1,
        )
    reports, predicted = {}, {}
    for name, values in features.items():
        reports[name] = {}
        for kind in ("linear", "mlp"):
            classifier = (
                LogisticRegression(C=1.0, max_iter=2000)
                if kind == "linear"
                else MLPClassifier(random_state=0)
            )
            pipeline = make_pipeline(StandardScaler(), classifier)
            pipeline.fit(values[:train_count].numpy(), labels[:train_count])
            result = pipeline.predict(values[train_count:].numpy())
            predicted[f"{name}/{kind}"] = result
            reports[name][kind] = {
                "accuracy": float(accuracy_score(labels[train_count:], result)),
                "macro_f1": float(
                    f1_score(
                        labels[train_count:], result, average="macro", zero_division=0
                    )
                ),
            }
    comparisons = {}
    for name in ("supervised-resnet18-seed0", "simsiam-full-seed0"):
        for kind in ("linear", "mlp"):
            source = predicted[f"unixcoder-base/{kind}"]
            own = predicted[f"{name}/{kind}"]
            fused = predicted[f"source+{name}/{kind}"]
            truth = labels[train_count:]
            comparisons[f"{name}/{kind}"] = {
                **paired(source, own, truth),
                "errors_corrected_by_fusion": float(
                    np.mean((source != truth) & (fused == truth))
                ),
                "new_errors_after_fusion": float(
                    np.mean((source == truth) & (fused != truth))
                ),
            }
    write_json(output / "result.json", reports)
    write_json(output / "paired.json", comparisons)
    write_json(
        output / "predictions.json",
        {
            "labels": labels[train_count:].tolist(),
            **{key: value.tolist() for key, value in predicted.items()},
        },
    )


def best_threshold(labels, scores):
    order = np.argsort(-scores)
    ranked = scores[order]
    ends = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
    true_positives = np.cumsum(labels[order])[ends]
    scores_f1 = 2 * true_positives / (labels.sum() + ends + 1)
    return float(ranked[ends[np.argmax(scores_f1)]])


def gptclonebench(
    data, models, output, *, device="cpu", batch_size=128, workers=4, size=224
):
    data, models, output = Path(data), Path(models), Path(output)
    pairs = {
        split: read_rows(data / f"{split}.jsonl") for split in ("calibration", "test")
    }
    codes = list(
        dict.fromkeys(
            row[key]
            for subset in pairs.values()
            for row in subset
            for key in ("left_code", "right_code")
        )
    )
    index = {code: i for i, code in enumerate(codes)}
    rows = [{"id": str(i), "code": code, "label": 0} for i, code in enumerate(codes)]
    labels = {
        split: np.array([row["label"] for row in subset])
        for split, subset in pairs.items()
    }
    reports, scores = {}, {}
    for name in (
        "unixcoder-base",
        "supervised-resnet18-seed0",
        "simsiam-full-seed0",
        "source-length",
    ):
        if name != "source-length":
            values = F.normalize(
                encode(
                    rows,
                    models / name,
                    device=device,
                    batch_size=batch_size,
                    workers=workers,
                    size=size,
                ),
                dim=1,
            ).numpy()
        by_split = {}
        for split, subset in pairs.items():
            if name == "source-length":
                lengths = np.array(
                    [[len(row["left_code"]), len(row["right_code"])] for row in subset]
                )
                by_split[split] = lengths.min(1) / np.maximum(lengths.max(1), 1)
            else:
                left = values[[index[row["left_code"]] for row in subset]]
                right = values[[index[row["right_code"]] for row in subset]]
                by_split[split] = np.einsum("ij,ij->i", left, right)
        threshold = best_threshold(labels["calibration"], by_split["calibration"])
        predicted = by_split["test"] >= threshold
        reports[name] = {
            "threshold": threshold,
            "f1": float(f1_score(labels["test"], predicted)),
            "accuracy": float(accuracy_score(labels["test"], predicted)),
            "average_precision": float(
                average_precision_score(labels["test"], by_split["test"])
            ),
        }
        scores[name] = {split: value.tolist() for split, value in by_split.items()}
    write_json(output / "result.json", reports)
    write_json(output / "scores.json", scores)
