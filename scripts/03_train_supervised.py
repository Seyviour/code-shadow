import argparse
from pathlib import Path

from shadow.augmentations import SELECTED
from shadow.training import train_visual
from shadow.utils import device_name

EPOCHS = 100
SEEDS = [0, 1, 2]


def main():
    parser = argparse.ArgumentParser(description="Train supervised shadow encoders.")
    parser.add_argument("--data", type=Path, default=Path("data/python800"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["resnet18", "resnet10t"],
        default=["resnet18", "resnet10t"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    for model in args.models:
        conditions = [("supervised", ())]
        if model == "resnet18":
            conditions.append(("augmented", SELECTED))
        for condition, operations in conditions:
            for seed in args.seeds if model == "resnet18" else [0]:
                output = args.results / "models" / f"{condition}-{model}-seed{seed}"
                train_visual(
                    args.data,
                    output,
                    model_name=model,
                    operations=operations,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    workers=args.workers,
                    device=device_name(args.device),
                    seed=seed,
                    size=args.size,
                )


if __name__ == "__main__":
    main()
