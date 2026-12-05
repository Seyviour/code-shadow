import argparse
from pathlib import Path

from shadow.data import render_dataset


def main():
    parser = argparse.ArgumentParser(description="Render canonical Python800 images.")
    parser.add_argument("--data", type=Path, default=Path("data/python800"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    render_dataset(args.data, args.size, args.workers)


if __name__ == "__main__":
    main()
