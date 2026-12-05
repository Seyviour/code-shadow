import argparse
from pathlib import Path

from shadow.evaluation import complementarity
from shadow.utils import device_name


def main():
    parser = argparse.ArgumentParser(
        description="Compare source and shadow representations."
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    complementarity(
        args.results,
        seeds=args.seeds,
        epochs=args.epochs,
        device=device_name(args.device),
    )


if __name__ == "__main__":
    main()
