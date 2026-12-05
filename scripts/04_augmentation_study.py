import argparse
from pathlib import Path

from shadow.augmentations import grid_conditions
from shadow.evaluation import evaluate_probe, feature_cache
from shadow.training import train_visual
from shadow.utils import device_name

EPOCHS = 50
PROBE_EPOCHS = 90


def main():
    parser = argparse.ArgumentParser(
        description="Compare individual and paired augmentations."
    )
    parser.add_argument("--data", type=Path, default=Path("data/python800"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["canonical", *grid_conditions(), "blank_lines", "blank_lines_share"],
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--probe-epochs", type=int, default=PROBE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    device = device_name(args.device)
    for condition in args.conditions:
        output = args.results / "augmentation" / condition
        if (output / "result.json").exists():
            continue
        operations = () if condition == "canonical" else condition.split("+")
        train_visual(
            args.data,
            output,
            objective="simsiam",
            operations=operations,
            asymmetric=True,
            probability=1.0,
            epochs=args.epochs,
            batch_size=args.batch_size,
            workers=args.workers,
            device=device,
            size=args.size,
        )
        features = feature_cache(
            args.data,
            output,
            output / "features.pt",
            device=device,
            batch_size=args.batch_size,
            workers=args.workers,
            size=args.size,
            splits=("train", "valid"),
        )
        score = evaluate_probe(
            features, output, epochs=args.probe_epochs, device=device, split="valid"
        )
        print(condition, score, flush=True)


if __name__ == "__main__":
    main()
