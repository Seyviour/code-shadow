import random

import torch
from PIL import ImageFilter
from torchvision import transforms as T

from . import _edits as edits
from .rendering import normalize, render_image, shadow

SOURCE = (
    "block_share",
    "assignments_share",
    "blank_lines_share_range",
    "type1_share",
    "rename",
)
RENDER = ("literal_widths", "spacing")
IMAGE = ("crop", "flip", "jitter", "grayscale", "blur")
OPERATIONS = (*SOURCE, *RENDER, *IMAGE)
SELECTED = ("block_share", "rename", "type1_share", "crop")
FULL = ("block", "literal_widths", "type1", "crop")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TO_TENSOR = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def grid_cell(first, second):
    stage = lambda op: 0 if op in SOURCE else 1 if op in RENDER else 2
    if first == second:
        return first
    if stage(first) > stage(second) or (
        first == "spacing" and second == "literal_widths"
    ):
        return None
    if second == "flip" and first in ("jitter", "grayscale", "blur"):
        return f"flip+{first}"
    return f"{first}+{second}"


def grid_conditions():
    return list(
        dict.fromkeys(
            cell
            for a in OPERATIONS
            for b in OPERATIONS
            if (cell := grid_cell(a, b)) is not None
        )
    )


def edit_source(source, operation, rng, bank, receiver):
    if operation == "rename":
        return edits._type2(source, rng)
    if operation == "type1":
        return edits._type1(source, rng)
    if operation == "type1_share":
        return edits.type1_share(source, rng, rng.uniform(0.05, 0.25))
    if operation == "blank_lines":
        return edits.blank_line(edits.blank_line(source, rng), rng)
    if operation in ("blank_lines_share", "blank_lines_share_range"):
        share = 0.5 if operation == "blank_lines_share" else rng.uniform(0.25, 0.75)
        return edits.blank_line_share(source, rng, rng, share)
    if operation in ("block", "block_share", "assignments", "assignments_share"):
        block = operation.startswith("block")
        pool = bank["type3_statements" if block else "type3_assignments"]
        insert = edits._type3_statements if block else edits._type3_assignments
        if operation.endswith("_share"):
            share = rng.uniform(0.25, 0.75) if block else rng.uniform(0.05, 0.25)
            return edits.insertion_share(source, rng, share, insert, pool, receiver)
        return insert(source, rng, pool, receiver)
    return source


def make_view(
    source,
    operations=(),
    *,
    bank=None,
    receiver=None,
    seed=0,
    probability=1.0,
    size=224,
):
    rng = random.Random(seed)
    operations = [op for op in operations if rng.random() < probability]
    for operation in operations:
        source = edit_source(source, operation, rng, bank, receiver)
    if "literal_widths" in operations:
        _, spans = edits.literal_view(
            source,
            normalize=normalize,
            number_width=rng.randint(1, 6),
            string_width=rng.randint(3, 8),
        )
    else:
        spans = shadow(source)
    minimum_span = rng.uniform(0.5, 1.0) if "spacing" in operations else None
    image = render_image(spans, size, minimum_span=minimum_span)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(rng.getrandbits(63))
        for operation in operations:
            if operation == "crop":
                image = T.RandomResizedCrop(size, scale=(0.2, 1.0))(image)
            elif operation == "flip":
                image = T.functional.hflip(image)
            elif operation == "jitter":
                image = T.ColorJitter(0.4, 0.4, 0.4, 0.1)(image)
            elif operation == "grayscale":
                image = T.functional.rgb_to_grayscale(image, num_output_channels=3)
            elif operation == "blur":
                image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.1, 2.0)))
    return image
