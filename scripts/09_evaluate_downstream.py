import argparse
from pathlib import Path

from shadow.evaluation import codecomplex, gptclonebench
from shadow.utils import device_name


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CodeComplex and GPTCloneBench."
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=["codecomplex", "gptclonebench"],
        default=["codecomplex", "gptclonebench"],
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    for name in args.benchmarks:
        evaluate = codecomplex if name == "codecomplex" else gptclonebench
        evaluate(
            args.data / name,
            args.results / "models",
            args.results / name,
            device=device_name(args.device),
            batch_size=args.batch_size,
            workers=args.workers,
            size=args.size,
        )


if __name__ == "__main__":
    main()
