import argparse
from pathlib import Path

from shadow.text import MODEL, finetune, save_base
from shadow.utils import device_name

EPOCHS = 10


def main():
    parser = argparse.ArgumentParser(description="Prepare and fine-tune UniXcoder.")
    parser.add_argument("--data", type=Path, default=Path("data/python800"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    base = args.results / "models/unixcoder-base"
    save_base(base, args.model)
    for seed in args.seeds:
        finetune(
            args.data,
            base,
            args.results / "models" / f"unixcoder-seed{seed}",
            seed=seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=device_name(args.device),
        )


if __name__ == "__main__":
    main()
