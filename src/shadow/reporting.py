import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .augmentations import IMAGE, OPERATIONS, grid_cell
from .rendering import render, shadow

LABELS = {
    "block_share": "Block insertion",
    "assignments_share": "Assignment insertion",
    "blank_lines_share_range": "Blank lines",
    "type1_share": "Line wrapping",
    "rename": "Identifier renaming",
    "literal_widths": "Literal widths",
    "spacing": "Token spacing",
    "crop": "Crop",
    "flip": "Flip",
    "jitter": "Color jitter",
    "grayscale": "Grayscale",
    "blur": "Blur",
}


def table(directory, name, rows):
    if not rows:
        return
    directory.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    with (directory / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    def cell(value):
        value = f"{value:.2f}" if isinstance(value, float) else str(value)
        return value.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

    lines = [
        r"\begin{tabular}{" + "l" * len(columns) + "}",
        r"\toprule",
        " & ".join(map(cell, columns)) + r" \\",
        r"\midrule",
    ]
    lines.extend(" & ".join(cell(row[key]) for key in columns) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (directory / f"{name}.tex").write_text("\n".join(lines) + "\n")


def heatmap(values, xlabels, ylabels, path):
    fig, ax = plt.subplots(
        figsize=(max(7, len(xlabels) * 0.64), max(2.6, len(ylabels) * 0.54))
    )
    image = ax.imshow(
        np.ma.masked_invalid(values), cmap="Blues", vmin=0, vmax=70, aspect="auto"
    )
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(ylabels)), ylabels, fontsize=8)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if value > 40 else "black",
                )
    fig.colorbar(image, ax=ax, label="Validation accuracy (%)", shrink=0.65)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figures(root, output):
    output.mkdir(parents=True, exist_ok=True)
    scores = {
        path.parent.name: 100 * json.loads(path.read_text())["valid_top1"]
        for path in (root / "augmentation").glob("*/result.json")
    }
    order = [*IMAGE, *(name for name in OPERATIONS if name not in IMAGE)]
    if scores:
        values = np.full((len(order), len(order)), np.nan)
        for i, first in enumerate(order):
            for j, second in enumerate(order):
                condition = grid_cell(first, second) or grid_cell(second, first)
                values[i, j] = scores.get(condition, np.nan)
        labels = [LABELS[name] for name in order]
        heatmap(values, labels, labels, output / "augmentation_grid.pdf")
        compact = np.array(
            [
                [scores.get(name, np.nan) for name in order],
                [
                    (
                        scores.get(grid_cell(name, "crop"), np.nan)
                        if name != "crop"
                        else np.nan
                    )
                    for name in order
                ],
            ]
        )
        heatmap(
            compact, labels, ["Alone", "+ Crop"], output / "augmentation_summary.pdf"
        )
    source = "def total(values):\n    result = 0\n    for value in values:\n        result += value\n    return result\n"
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.2))
    axes[0].text(0, 0.9, source, family="monospace", fontsize=10, va="top")
    axes[1].imshow(render(shadow(source)), interpolation="nearest")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "code_shadow_example.pdf")
    plt.close(fig)


def build(root):
    root = Path(root)
    output = root / "tables"
    scores = {
        path.parent.name: json.loads(path.read_text())
        for path in sorted((root / "python800").glob("*/result.json"))
    }
    table(
        output,
        "python800",
        [
            {"model": name, "top1": 100 * row["top1"], "top5": 100 * row["top5"]}
            for name, row in scores.items()
        ],
    )
    groups = defaultdict(list)
    for name, row in scores.items():
        groups[re.sub(r"-seed\d+$", "", name)].append(row)
    summaries = []
    for name, rows in groups.items():
        result = {"model": name, "seeds": len(rows)}
        for metric in ("top1", "top5"):
            values = [100 * row[metric] for row in rows]
            result[metric] = float(np.mean(values))
            result[f"{metric}_sd"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else ""
            )
        summaries.append(result)
    table(output, "python800_summary", summaries)
    for name in ("complementarity", "gptclonebench"):
        path = root / name / "result.json"
        if path.exists():
            rows = json.loads(path.read_text())
            table(
                output,
                name,
                [
                    {
                        "model": model,
                        **{
                            key: (value if key == "threshold" else 100 * value)
                            for key, value in row.items()
                            if key != "paired"
                        },
                    }
                    for model, row in rows.items()
                ],
            )
            if name == "complementarity":
                table(
                    output,
                    "python800_disagreement",
                    [
                        {
                            "model": model,
                            **{
                                key: 100 * value for key, value in row["paired"].items()
                            },
                        }
                        for model, row in rows.items()
                        if "paired" in row
                    ],
                )
    path = root / "complementarity/seed_pairs.json"
    if path.exists():
        pairs = json.loads(path.read_text())
        summary = []
        for name in ("within_unixcoder", "text_shadow"):
            for metric in ("disagreement", "first_errors_covered"):
                rows = pairs[name]
                if name == "within_unixcoder" and metric == "disagreement":
                    rows = [
                        row for row in rows if row["first_seed"] < row["second_seed"]
                    ]
                values = [100 * row[metric] for row in rows]
                if values:
                    summary.append(
                        {
                            "comparison": name,
                            "metric": metric,
                            "mean": float(np.mean(values)),
                            "sd": (
                                float(np.std(values, ddof=1)) if len(values) > 1 else ""
                            ),
                        }
                    )
        table(output, "seed_comparison", summary)
        table(
            output,
            "seed_pairs",
            [
                {
                    "text_seed": row["text_seed"],
                    "shadow_seed": row["shadow_seed"],
                    "errors_covered": 100 * row["first_errors_covered"],
                }
                for row in pairs["text_shadow"]
            ],
        )
        table(
            output,
            "shared_errors",
            [
                {"shadow_seed": seed, "errors_covered": 100 * value}
                for seed, value in pairs["shared_errors_covered"].items()
            ],
        )
    path = root / "codecomplex/result.json"
    if path.exists():
        rows = json.loads(path.read_text())
        table(
            output,
            "codecomplex",
            [
                {
                    "model": name,
                    "probe": probe,
                    **{key: 100 * value for key, value in metrics.items()},
                }
                for name, probes in rows.items()
                for probe, metrics in probes.items()
            ],
        )
        paired = json.loads((root / "codecomplex/paired.json").read_text())
        table(
            output,
            "codecomplex_disagreement",
            [
                {
                    "model_probe": name,
                    **{key: 100 * value for key, value in row.items()},
                }
                for name, row in paired.items()
            ],
        )
    table(
        output,
        "augmentation",
        [
            {
                "condition": path.parent.name,
                "accuracy": 100 * json.loads(path.read_text())["valid_top1"],
            }
            for path in sorted((root / "augmentation").glob("*/result.json"))
        ],
    )
    figures(root, root / "figures")
    print(f'Tables: {output}\nFigures: {root / "figures"}', flush=True)
