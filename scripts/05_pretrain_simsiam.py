import argparse
from pathlib import Path

from shadow.augmentations import FULL, SELECTED
from shadow.training import train_visual
from shadow.utils import device_name

EPOCHS = 100


def main():
    parser = argparse.ArgumentParser(
        description="Pretrain the SimSiam shadow encoders."
    )
    parser.add_argument("--data", type=Path, default=Path("data/python800"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--recipe", choices=["selected", "full"], default="selected")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    full = args.recipe == "full"
    for seed in args.seeds:
        name = f'simsiam-{"full" if full else "resnet18"}-seed{seed}'
        train_visual(
            args.data,
            args.results / "models" / name,
            objective="simsiam",
            operations=FULL if full else SELECTED,
            epochs=args.epochs,
            batch_size=args.batch_size,
            workers=args.workers,
            device=device_name(args.device),
            seed=seed,
            size=args.size,
        )


if __name__ == "__main__":
    main()
