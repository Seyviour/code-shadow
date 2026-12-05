from __future__ import annotations
import ast
import bisect
import warnings
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from math import ceil
from typing import Iterable
import black
import numpy as np
from PIL import Image
from pygments.lexers import PythonLexer
from pygments.styles import get_style_by_name
from pygments.token import Comment, String, Text, _TokenType

RGB = tuple[int, int, int]


@dataclass(frozen=True, order=True)
class Span:
    row: int
    col: int
    width: int
    category: _TokenType


Shadow = tuple[Span, ...]
REMOVED = (Comment, String.Doc)
TOKEN_SPACING = "preserve leading indentation; ignore whitespace between tokens"


def normalize(spans: Iterable[Span]) -> Shadow:
    spans = sorted(spans)
    kept = [s for s in spans if not any((s.category in r for r in REMOVED))]
    emptied = sorted({s.row for s in spans} - {s.row for s in kept})
    return tuple(
        (
            Span(s.row - bisect.bisect_left(emptied, s.row), s.col, s.width, s.category)
            for s in kept
            if s.width > 0
        )
    )


@dataclass(frozen=True)
class RenderConfig:
    cell_w: int = 3
    cell_h: int = 4
    box_h: int = 3
    gap: int = 1
    margin: int = 1
    style: str = "lovelace"


def _layout(shadow: Shadow, cfg: RenderConfig):
    row = None
    x = cfg.margin
    for s in shadow:
        if s.row != row:
            row = s.row
            x = cfg.margin + s.col * cfg.cell_w
        x1 = x + max(s.width * cfg.cell_w - cfg.gap, 1)
        yield (s, x, x1)
        x = x1 + cfg.gap


def image_size(shadow: Shadow, cfg: RenderConfig = RenderConfig()) -> tuple[int, int]:
    right = max((x1 + cfg.gap for _, _, x1 in _layout(shadow, cfg)), default=cfg.margin)
    rows = max((s.row for s in shadow), default=0) + 1
    return (right + cfg.margin, 2 * cfg.margin + rows * cfg.cell_h)


def spaced_boxes(shadow, cfg, width, minimum_span):
    layout = _layout(shadow, cfg)
    if minimum_span is None:
        yield from layout
        return
    for _, group in groupby(layout, key=lambda item: item[0].row):
        line = list(group)
        start = line[0][1]
        gaps = len(line) - 1
        extra = ceil(minimum_span * (width - cfg.margin - start)) - (
            line[-1][2] - start
        )
        for index, (token, left, right) in enumerate(line):
            offset = (index * extra + gaps // 2) // gaps if gaps and extra > 0 else 0
            yield (token, left + offset, right + offset)


def render(
    shadow: Shadow, cfg: RenderConfig = RenderConfig(), *, minimum_span=None
) -> np.ndarray:
    width, height = image_size(shadow, cfg)
    boxes = _layout(shadow, cfg)
    if minimum_span is not None:
        side = max(width, height) - cfg.gap
        boxes = list(spaced_boxes(shadow, cfg, side, minimum_span))
        width = (
            max((right + cfg.gap for _, _, right in boxes), default=cfg.margin)
            + cfg.margin
        )
    img = np.empty((height, width, 3), np.uint8)
    background = _background(cfg.style)
    img[:] = background
    style = get_style_by_name(cfg.style)
    for s, x0, x1 in boxes:
        y0 = cfg.margin + s.row * cfg.cell_h
        img[y0 : y0 + cfg.box_h, x0:x1] = color(s.category, cfg.style)
        if cfg.box_h >= 3 and style.style_for_token(s.category)["underline"]:
            img[y0 + cfg.box_h // 2, x0:x1] = background
    return img


def render_image(shadow: Shadow, size: int = 224, *, minimum_span=None) -> Image.Image:
    raw = Image.fromarray(render(shadow, minimum_span=minimum_span))
    scale = size / max(raw.size)
    fitted_size = tuple((max(1, round(side * scale)) for side in raw.size))
    fitted = raw.resize(fitted_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), raw.getpixel((0, 0)))
    canvas.paste(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
    return canvas


@lru_cache(maxsize=None)
def color(ttype: _TokenType, style: str) -> RGB:
    st = get_style_by_name(style)
    t = ttype
    while t is not None:
        c = st.style_for_token(t)["color"]
        if c:
            return _rgb(c)
        t = t.parent
    return (0, 0, 0)


@lru_cache(maxsize=None)
def _background(style: str) -> RGB:
    return _rgb(get_style_by_name(style).background_color)


def _rgb(hex_color: str) -> RGB:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def save(img: np.ndarray, path: str) -> None:
    Image.fromarray(img).save(path)


TAB_SIZE = 4
BLACK_LINE_LENGTH = 74
_lexer = PythonLexer(stripnl=False)
_black_mode = black.Mode(line_length=BLACK_LINE_LENGTH)


def format_code(source: str) -> str | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            ast.parse(source)
        except SyntaxError:
            return None
    try:
        return black.format_str(source, mode=_black_mode)
    except black.InvalidInput:
        return None


def extract(source: str) -> list[Span]:
    spans: list[Span] = []
    row = 0
    line_so_far = ""
    for ttype, value in _lexer.get_tokens(source):
        parts = value.split("\n")
        for i, part in enumerate(parts):
            if i > 0:
                row += 1
                line_so_far = ""
            if ttype not in Text:
                body = part.strip()
                if body:
                    lead = part[: len(part) - len(part.lstrip())]
                    c0 = len((line_so_far + lead).expandtabs(TAB_SIZE))
                    c1 = len((line_so_far + lead + body).expandtabs(TAB_SIZE))
                    spans.append(Span(row, c0, c1 - c0, ttype))
                elif 0 < i < len(parts) - 1:
                    spans.append(Span(row, 0, 0, ttype))
            line_so_far += part
    return spans


def shadow(source: str) -> Shadow:
    return normalize(extract(source))
