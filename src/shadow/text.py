from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .utils import autocast, read_rows, seed_all, write_json

MODEL = "microsoft/unixcoder-base"


def token_ids(tokenizer, source, finetuned=False):
    prefix = [tokenizer.cls_token]
    if finetuned:
        source = " ".join(source.split())
    else:
        prefix += ["<encoder-only>", tokenizer.sep_token]
    limit = (400 if finetuned else 1024) - len(prefix) - 1
    tokens = prefix + tokenizer.tokenize(source)[:limit] + [tokenizer.sep_token]
    return torch.tensor(tokenizer.convert_tokens_to_ids(tokens))


def collate(batch, pad):
    ids, labels = zip(*batch)
    return pad_sequence(ids, batch_first=True, padding_value=pad), torch.tensor(labels)


def save_base(directory, model=MODEL):
    from transformers import AutoModel, AutoTokenizer

    directory = Path(directory)
    if not (directory / "config.json").exists():
        AutoTokenizer.from_pretrained(model).save_pretrained(directory)
        AutoModel.from_pretrained(model, add_pooling_layer=False).save_pretrained(
            directory
        )


@torch.no_grad()
def embed(sources, directory, device, batch_size=32):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = (
        AutoModel.from_pretrained(directory, add_pooling_layer=False).to(device).eval()
    )
    finetuned = getattr(model.config, "shadow_finetuned", False)
    tokens = [token_ids(tokenizer, source, finetuned) for source in sources]
    output = []
    for start in range(0, len(tokens), batch_size):
        ids = pad_sequence(
            tokens[start : start + batch_size],
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        ).to(device)
        mask = ids.ne(tokenizer.pad_token_id)
        with autocast(device):
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        features = (
            hidden[:, 0]
            if finetuned
            else (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        )
        output.append(features.cpu())
    return torch.cat(output)


def finetune(data, base, output, *, seed=0, epochs=10, batch_size=32, device="cpu"):
    from transformers import (
        AutoTokenizer,
        RobertaForSequenceClassification,
        get_linear_schedule_with_warmup,
    )

    output = Path(output)
    if (output / "config.json").exists():
        return
    output.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(base)
    rows = {
        split: read_rows(Path(data) / f"{split}.jsonl") for split in ("train", "valid")
    }
    classes = max(row["label"] for row in rows["train"]) + 1
    model = RobertaForSequenceClassification.from_pretrained(
        base, num_labels=classes
    ).to(device)
    model.config.shadow_finetuned = True
    loaders = {
        split: DataLoader(
            [
                (token_ids(tokenizer, row["code"], True), row["label"])
                for row in selected
            ],
            batch_size=batch_size,
            shuffle=split == "train",
            collate_fn=partial(collate, pad=tokenizer.pad_token_id),
        )
        for split, selected in rows.items()
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.0)
    steps = epochs * len(loaders["train"])
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
    best, start, history = -1.0, 0, []
    last = output / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        start, best, history = saved["epoch"], saved["best"], saved["history"]
    for epoch in range(start, epochs):
        seed_all(seed + epoch)
        record = {"epoch": epoch + 1}
        for split, loader in loaders.items():
            training = split == "train"
            model.train(training)
            correct = 0
            with torch.set_grad_enabled(training):
                for ids, labels in loader:
                    ids, labels = ids.to(device), labels.to(device)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    with autocast(device):
                        logits = model(
                            input_ids=ids, attention_mask=ids.ne(tokenizer.pad_token_id)
                        ).logits
                        loss = F.cross_entropy(logits, labels)
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        schedule.step()
                    correct += int((logits.argmax(1) == labels).sum())
            record[f"{split}_accuracy"] = correct / len(loader.dataset)
        if record["valid_accuracy"] > best:
            best = record["valid_accuracy"]
            model.save_pretrained(output / "best")
            tokenizer.save_pretrained(output / "best")
        history.append(record)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "epoch": epoch + 1,
                "best": best,
                "history": history,
            },
            last,
        )
        write_json(output / "history.json", history)
        print(f"{output.name}: {record}", flush=True)
    selected = RobertaForSequenceClassification.from_pretrained(output / "best")
    selected.roberta.save_pretrained(output)
    tokenizer.save_pretrained(output)
