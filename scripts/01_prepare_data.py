import argparse
import shutil
from pathlib import Path

from shadow.data import CODENET_URL, download, prepare_full_python, prepare_python800


def main():
    parser = argparse.ArgumentParser(description="Prepare the datasets.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--python800-archive", type=Path)
    parser.add_argument("--full-archive", type=Path)
    parser.add_argument("--full-python", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--problems", type=int)
    parser.add_argument("--per-problem", type=int)
    args = parser.parse_args()
    if not all(
        (args.data / "python800" / f"{split}.jsonl").exists()
        for split in ("train", "valid", "test")
    ):
        archive = args.python800_archive or download(
            f"{CODENET_URL}/Project_CodeNet_Python800.tar.gz",
            args.data / "raw/Project_CodeNet_Python800.tar.gz",
        )
        prepare_python800(
            archive,
            args.data / "python800",
            seed=args.seed,
            workers=args.workers,
            problems=args.problems,
            per_problem=args.per_problem,
        )
    bundled = Path(__file__).resolve().parents[1] / "data"
    for name, splits in (
        ("codecomplex", ("train", "valid", "test")),
        ("gptclonebench", ("calibration", "test")),
    ):
        destination = args.data / name
        destination.mkdir(parents=True, exist_ok=True)
        for split in splits:
            source = bundled / name / f"{split}.jsonl"
            target = destination / source.name
            if source.resolve() != target.resolve():
                shutil.copy2(source, target)
    if args.full_python and not (args.data / "full_python/train.jsonl").exists():
        archive = args.full_archive or download(
            f"{CODENET_URL}/Project_CodeNet.tar.gz",
            args.data / "raw/Project_CodeNet.tar.gz",
        )
        prepare_full_python(
            archive, args.data / "python800", args.data / "full_python", args.workers
        )


if __name__ == "__main__":
    main()
