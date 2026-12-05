import argparse
from pathlib import Path

from shadow.reporting import build


def main():
    parser = argparse.ArgumentParser(
        description="Build result tables and paper figures."
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    build(args.results)


if __name__ == "__main__":
    main()
