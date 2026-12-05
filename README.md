# Texture-shadow results

| Model | Top-1 (%) | Top-5 (%) |
| --- | --- | --- |
| ResNet-10T | 85.66 | 95.37 |
| ResNet-18 | 87.19 | 96.22 |

Supervised Python800 validation results omitted from the submitted paper.
Texture shadows replace token colors with monochrome patterns while preserving
token positions and sizes.

# Code Shadow replication

Shared functions live in `src/shadow/`. Run the scripts from the repository root.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Full run

```bash
bash scripts/full_run.sh
```

This prepares the data, trains the models, evaluates them, and builds the tables
and figures. It includes full-Python pretraining. `DATA`, `RESULTS`, `DEVICE`, and
`PYTHON` can be set when calling the script:

```bash
DEVICE=cuda RESULTS=results bash scripts/full_run.sh
```

## Individual steps

| Script | Output |
| --- | --- |
| `01_prepare_data.py` | Python800 splits; use `--full-python` to prepare the full Python pool too |
| `02_render_shadows.py` | Canonical images in `data/python800/images/` |
| `03_train_supervised.py` | Supervised ResNet-18 and ResNet-10T models |
| `04_augmentation_study.py` | Individual/pair augmentation scores and blank-line comparisons |
| `05_pretrain_simsiam.py` | Self-supervised shadow models |
| `06_train_unixcoder.py` | Base and fine-tuned UniXcoder models |
| `07_evaluate_python800.py` | Frozen-feature probes, predictions, and classification scores |
| `08_complementarity.py` | Fusion, noise control, disagreement, and seed comparisons |
| `09_evaluate_downstream.py` | CodeComplex and GPTCloneBench results |
| `10_make_tables_and_figures.py` | CSV/LaTeX tables and PDF figures |

Each script has `--help`. Common experiment settings are near the top of the scripts.

```bash
python scripts/01_prepare_data.py
python scripts/02_render_shadows.py
python scripts/03_train_supervised.py --models resnet18 --seeds 0
python scripts/07_evaluate_python800.py --models supervised-resnet18-seed0 augmented-resnet18-seed0
python scripts/10_make_tables_and_figures.py
```

Full-Python pretraining can also run separately:

```bash
python scripts/01_prepare_data.py --full-python
python scripts/05_pretrain_simsiam.py --data data/full_python --recipe full --seeds 0
```

## Data and results

`data/python800/` contains `train.jsonl`, `valid.jsonl`, `test.jsonl`, and cached
images. The split files contain the source code, problem label, and submission ID.
Augmented views are generated during training; donor fragments are cached in
`donors.pt`. `data/full_python/train.jsonl` contains the larger pretraining pool.

The small downstream inputs are included: CodeComplex's @CAL train/validation/test
partitions in `data/codecomplex/`, and 190 calibration plus 200 test pairs in
`data/gptclonebench/`. Evaluation reads these files directly.

Python800 and the full Python corpus come from IBM Project CodeNet. CodeComplex
comes from CodeComplex-Data with the @CAL problem split. The GPTCloneBench inputs
are the Python Type 4 pairs used for the paper's comparison.

Existing CodeNet downloads can be supplied with `--python800-archive` and
`--full-archive` on script 01.

`results/models/` holds checkpoints. Other result folders hold feature caches,
predictions, and scores. Tables go to `results/tables/`, figures to
`results/figures/`. Finished training runs and Python800 probes are reused;
unfinished training resumes from `last.pt`. Remove a run's folder to start it again.
