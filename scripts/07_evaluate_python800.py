import argparse
from pathlib import Path

from shadow.evaluation import evaluate_probe, feature_cache, paper_models
from shadow.utils import device_name

EPOCHS = 90


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate frozen encoders on Python800."
    )
    parser.add_argument("--data", type=Path, default=Path("data/python800"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", default=paper_models())
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    device = device_name(args.device)
    for name in args.models:
        output = args.results / "python800" / name
        if (output / "result.json").exists():
            continue
        features = feature_cache(
            args.data,
            args.results / "models" / name,
            output / "features.pt",
            device=device,
            batch_size=args.batch_size,
            workers=args.workers,
            size=args.size,
        )
        report = evaluate_probe(features, output, epochs=args.epochs, device=device)
        print(name, report, flush=True)


if __name__ == "__main__":
    main()
