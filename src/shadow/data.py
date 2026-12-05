import csv
import hashlib
import io
import json
import random
import re
import shutil
import tarfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from pygments.lexers import PythonLexer
from pygments.token import Comment, String, Text

from .rendering import format_code
from .utils import read_rows, write_rows

CODENET_URL = "https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-project-codenet/1.0.0"


def download(url, path):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name}", flush=True)
    partial = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url) as source, partial.open("wb") as target:
        shutil.copyfileobj(source, target)
    partial.replace(path)
    return path


def parallel_map(function, items, workers):
    if workers == 0:
        yield from map(function, items)
        return
    items = iter(items)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(items, 512)):
            yield from pool.map(function, batch, chunksize=16)


def token_key(code):
    tokens = [
        (str(kind), value)
        for kind, value in PythonLexer().get_tokens(code)
        if kind not in Text and kind not in Comment and kind not in String.Doc
    ]
    return hashlib.sha256(json.dumps(tokens).encode()).digest()


def canonical_row(row):
    return {**row, "code": format_code(row["code"]) or row["code"]}


def split_programs(rows, seed=0):
    groups, seen = defaultdict(list), set()
    for row in sorted(rows, key=lambda row: (row["problem"], row["id"])):
        key = token_key(row["code"])
        if key not in seen:
            seen.add(key)
            groups[row["problem"]].append(row)
    splits = {"train": [], "valid": [], "test": []}
    for label, (problem, programs) in enumerate(groups.items()):
        programs = [{**row, "label": label} for row in programs]
        random.Random(f"{seed}:{problem}").shuffle(programs)
        test = len(programs) // 5
        valid = (len(programs) - test) // 5
        splits["test"].extend(programs[:test])
        splits["valid"].extend(programs[test : test + valid])
        splits["train"].extend(programs[test + valid :])
    return splits


def prepare_python800(
    archive, output, *, seed=0, workers=4, problems=None, per_problem=None
):
    output = Path(output)
    if all(
        (output / f"{split}.jsonl").exists() for split in ("train", "valid", "test")
    ):
        return
    groups = defaultdict(list)
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            source.members.clear()
            match = re.search(r"(p\d{5})/(s\d{9})\.py$", member.name)
            if member.isfile() and match:
                problem, submission = match.groups()
                code = (
                    source.extractfile(member).read().decode("utf-8", errors="replace")
                )
                groups[problem].append(
                    {"id": submission, "problem": problem, "code": code}
                )
    rows = [
        row
        for problem in sorted(groups)[:problems]
        for row in sorted(groups[problem], key=lambda row: row["id"])[:per_problem]
    ]
    rows = list(parallel_map(canonical_row, rows, workers))
    for split, selected in split_programs(rows, seed).items():
        write_rows(output / f"{split}.jsonl", selected)
        print(f"Python800 {split}: {len(selected):,}", flush=True)


def load_splits(directory):
    return {
        split: read_rows(Path(directory) / f"{split}.jsonl")
        for split in ("train", "valid", "test")
    }


def prepare_full_python(archive, reference, output, workers=4):
    output = Path(output) / "train.jsonl"
    if output.exists():
        return
    held_out = read_rows(Path(reference) / "valid.jsonl") + read_rows(
        Path(reference) / "test.jsonl"
    )
    excluded_ids = {row["id"] for row in held_out}
    excluded_tokens = {token_key(row["code"]) for row in held_out}
    candidates = set()
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            source.members.clear()
            if not member.isfile() or not re.search(
                r"metadata/p\d{5}\.csv$", member.name
            ):
                continue
            content = source.extractfile(member).read().decode("utf-8")
            for row in csv.DictReader(io.StringIO(content)):
                if (
                    row["language"] == "Python"
                    and row["status"] == "Accepted"
                    and re.match(
                        r"^(?:(?:C?Python|PyPy)\s*3\b|C?Python\s*\(\s*3\b)",
                        row["original_language"],
                        re.I,
                    )
                    and row["submission_id"] not in excluded_ids
                ):
                    candidates.add(row["submission_id"])

    def sources():
        with tarfile.open(archive, "r|gz") as source:
            for member in source:
                source.members.clear()
                match = re.search(r"data/(p\d{5})/Python/(s\d{9})\.[^/]+$", member.name)
                if member.isfile() and match and match[2] in candidates:
                    yield {
                        "id": match[2],
                        "problem": match[1],
                        "label": 0,
                        "code": source.extractfile(member)
                        .read()
                        .decode("utf-8", errors="replace"),
                    }

    def selected():
        count = 0
        for row in parallel_map(canonical_row, sources(), workers):
            if token_key(row["code"]) not in excluded_tokens:
                yield row
                count += 1
                if count % 10000 == 0:
                    print(f"Full Python: {count:,}", flush=True)

    temporary = output.with_suffix(".part")
    write_rows(temporary, selected())
    temporary.replace(output)


def render_one(item):
    from .rendering import render_image, shadow

    row, directory, size = item
    path = Path(directory) / f"{row['id']}.png"
    if not path.exists():
        render_image(shadow(row["code"]), size).save(path)


def render_dataset(directory, size=224, workers=4):
    directory = Path(directory)
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = [row for split in load_splits(directory).values() for row in split]
    for index, _ in enumerate(
        parallel_map(render_one, ((r, images, size) for r in rows), workers), 1
    ):
        if index % 10000 == 0:
            print(f"Rendered {index:,}/{len(rows):,}", flush=True)
