"""Evaluate transfer from code shadows to ImageNet with 1% of its labels."""

import argparse
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from shadow.imagenet_data import build_datasets
from shadow.models import Supervised
from shadow.utils import autocast, device_name, seed_all


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_model(condition, checkpoint):
    model = Supervised("resnet18", 1000)
    if condition.startswith("shadow-"):
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.backbone.load_state_dict(weights.get("state_dict", weights), strict=True)
    model.backbone.requires_grad_(condition.endswith("-finetune"))
    nn.init.zeros_(model.classifier.weight)
    nn.init.zeros_(model.classifier.bias)
    return model


def train_epoch(model, loader, optimizer, scheduler, device, frozen):
    model.train()
    if frozen:
        model.backbone.eval()  # Preserve the running means and variances too.
    loss_sum = torch.zeros((), device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            loss = nn.functional.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_sum += loss.detach() * labels.numel()
    return loss_sum.item() / len(loader.dataset)


@torch.inference_mode()
def score(model, loader, device):
    model.eval()
    labels, rankings = [], []
    for images, target in loader:
        with autocast(device):
            logits = model(images.to(device, non_blocking=True))
        rankings.append(logits.topk(5).indices.cpu())
        labels.append(target)
    return torch.cat(labels), torch.cat(rankings)


def save_atomic(value, path):
    partial = path.with_name(path.name + ".tmp")
    torch.save(value, partial)
    partial.replace(path)


def run(args):
    import json

    seed_all(args.seed)
    device = device_name(args.device)
    frozen = args.condition.endswith("-linear")
    epochs = args.epochs if args.epochs is not None else (90 if frozen else 60)
    lr = (0.1 if frozen else 0.05) * args.batch_size / 256
    train, valid = build_datasets(args.data, args.subset, args.subset_list)
    model = make_model(args.condition, args.checkpoint).to(device)
    options = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.startswith("cuda"),
    )
    generator = torch.Generator()
    loader = DataLoader(train, shuffle=True, generator=generator, **options)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=lr, momentum=0.9, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(loader)
    )
    config = {
        "condition": args.condition,
        "model": "resnet18",
        "subset": args.subset,
        "subset_sha256": digest(args.subset_list),
        "initial_checkpoint_sha256": (
            digest(args.checkpoint) if args.condition.startswith("shadow-") else None
        ),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": epochs,
        "train_count": len(train),
        "validation_count": len(valid),
        "initial_lr": lr,
        "optimizer": "Nesterov SGD, momentum 0.9, zero weight decay",
        "schedule": "per-step cosine, no warmup",
        "precision": "bf16-mixed" if device.startswith("cuda") else "float32",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "result.json"
    if result_path.exists():
        if json.loads(result_path.read_text())["config"] != config:
            raise ValueError(f"Different experiment already completed in {args.output}")
        print(f"Already scored: {result_path}", flush=True)
        return
    last = args.output / "last.pt"
    losses = []
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError(f"Experiment settings differ from {last}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        losses = saved["train_loss"]
        print(f"Resuming after epoch {len(losses)}", flush=True)
        del saved

    for epoch in range(len(losses), epochs):
        seed_all(args.seed + epoch)
        generator.manual_seed(args.seed + epoch)
        loss = train_epoch(model, loader, optimizer, scheduler, device, frozen)
        losses.append(loss)
        save_atomic(
            {
                "config": config,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "train_loss": losses,
            },
            last,
        )
        print(
            f"{args.condition} epoch {epoch + 1}/{epochs}: loss={loss:.4f}", flush=True
        )

    labels, top5 = score(model, DataLoader(valid, shuffle=False, **options), device)
    correct = top5.eq(labels[:, None])
    result = {
        "config": config,
        "scored_epoch": epochs,
        "val_top1": correct[:, 0].sum().item() / len(labels),
        "val_top5": correct.any(1).sum().item() / len(labels),
    }
    save_atomic(
        {
            "image_ids": [Path(path).name for path, _ in valid.samples],
            "classes": train.classes,
            "labels": labels,
            "top5": top5,
        },
        args.output / "predictions.pt",
    )
    partial = result_path.with_suffix(".tmp")
    partial.write_text(json.dumps(result, indent=2) + "\n")
    partial.replace(result_path)
    print(f"Validation top-1 {result['val_top1']:.2%}, top-5 {result['val_top5']:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--subset", choices=["1pct"], default="1pct")
    parser.add_argument("--subset-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--condition",
        choices=[
            "random-linear",
            "shadow-linear",
            "random-finetune",
            "shadow-finetune",
        ],
        required=True,
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--epochs", type=int, help="Override the published training budget"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.condition.startswith("shadow-") and args.checkpoint is None:
        parser.error("the shadow conditions require --checkpoint")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    run(args)


if __name__ == "__main__":
    main()
