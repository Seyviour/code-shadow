import math
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ._edits import build_insertions
from .augmentations import TO_TENSOR, make_view
from .data import parallel_map
from .models import SimSiam, Supervised
from .rendering import format_code, render_image, shadow
from .utils import autocast, read_rows, seed_all, write_json


def donor_fragments(item):
    index, row = item
    return build_insertions(row["code"], index)


def donor_bank(data, rows, workers=4):
    path = Path(data) / "donors.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    bank = {"type3_assignments": [], "type3_statements": []}
    for parts in parallel_map(donor_fragments, enumerate(rows), workers):
        for key in bank:
            bank[key].append(parts[key])
    torch.save(bank, path)
    return bank


class Images(Dataset):
    def __init__(
        self,
        rows,
        images=None,
        *,
        operations=(),
        bank=None,
        paired=False,
        asymmetric=False,
        probability=1.0,
        size=224,
    ):
        self.rows, self.images, self.operations = rows, images, operations
        self.bank, self.paired, self.asymmetric = bank, paired, asymmetric
        self.probability, self.size, self.epoch = probability, size, 0

    def __len__(self):
        return len(self.rows)

    def canonical(self, index):
        row = self.rows[index]
        path = Path(self.images) / f"{row['id']}.png" if self.images else None
        if path and path.exists():
            with Image.open(path) as image:
                return TO_TENSOR(image.convert("RGB"))
        code = format_code(row["code"]) or row["code"]
        return TO_TENSOR(render_image(shadow(code), self.size))

    def view(self, index, branch):
        if not self.operations:
            return self.canonical(index)
        return TO_TENSOR(
            make_view(
                self.rows[index]["code"],
                self.operations,
                bank=self.bank,
                receiver=index,
                seed=f"{self.epoch}:{index}:{branch}",
                probability=self.probability,
                size=self.size,
            )
        )

    def __getitem__(self, index):
        label = self.rows[index].get("label", 0)
        if self.paired:
            first = self.canonical(index) if self.asymmetric else self.view(index, 0)
            return (first, self.view(index, 1)), label
        return self.view(index, 0), label


@torch.no_grad()
def classifier_accuracy(model, loader, device):
    model.eval()
    correct = 0
    for images, labels in loader:
        with autocast(device):
            logits = model(images.to(device))
        correct += int((logits.argmax(1).cpu() == labels).sum())
    return correct / len(loader.dataset)


def train_visual(
    data,
    output,
    *,
    model_name="resnet18",
    objective="supervised",
    operations=(),
    epochs=100,
    batch_size=128,
    workers=4,
    device="cpu",
    seed=0,
    probability=0.75,
    asymmetric=False,
    size=224,
):
    data, output = Path(data), Path(output)
    if (output / "backbone.pt").exists():
        print(f'Using {output / "backbone.pt"}', flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    rows = read_rows(data / "train.jsonl")
    bank = (
        donor_bank(data, rows, workers)
        if any("block" in op or "assignments" in op for op in operations)
        else None
    )
    simsiam = objective == "simsiam"
    dataset = Images(
        rows,
        data / "images",
        operations=operations,
        bank=bank,
        paired=simsiam,
        asymmetric=asymmetric,
        probability=probability,
        size=size,
    )
    batch_size = min(batch_size, len(rows))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        drop_last=True,
    )
    model = (
        SimSiam(model_name)
        if simsiam
        else Supervised(model_name, max(r["label"] for r in rows) + 1)
    )
    model.to(device)
    learning_rate = 0.05 * batch_size / 256 if simsiam else 0.05
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4
    )
    validation = None
    if not simsiam:
        validation = DataLoader(
            Images(read_rows(data / "valid.jsonl"), data / "images", size=size),
            batch_size=batch_size,
            num_workers=workers,
        )
    start, history = 0, []
    if (output / "last.pt").exists():
        saved = torch.load(output / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start, history = saved["epoch"], saved["history"]
    for epoch in range(start, epochs):
        seed_all(seed + epoch)
        dataset.epoch = epoch
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * (1 + math.cos(math.pi * epoch / epochs)) / 2
        total, count = 0.0, 0
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                if simsiam:
                    loss = model.loss(images[0].to(device), images[1].to(device))
                else:
                    loss = F.cross_entropy(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
            count += len(labels)
        record = {"epoch": epoch + 1, "loss": total / count}
        if validation is not None:
            record["valid_accuracy"] = classifier_accuracy(model, validation, device)
        history.append(record)
        print(f"{output.name}: {record}", flush=True)
        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
            },
            output / "last.pt",
        )
        write_json(output / "history.json", history)
    torch.save(
        {"model": model_name, "state_dict": model.backbone.state_dict()},
        output / "backbone.pt",
    )
