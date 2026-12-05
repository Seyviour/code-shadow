#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python="${PYTHON:-python}"
data="${DATA:-data}"
results="${RESULTS:-results}"
device="${DEVICE:-auto}"

"$python" scripts/01_prepare_data.py --data "$data" --full-python
"$python" scripts/02_render_shadows.py --data "$data/python800"
"$python" scripts/03_train_supervised.py --data "$data/python800" --results "$results" --device "$device"
"$python" scripts/04_augmentation_study.py --data "$data/python800" --results "$results" --device "$device"
"$python" scripts/05_pretrain_simsiam.py --data "$data/python800" --results "$results" --device "$device"
"$python" scripts/05_pretrain_simsiam.py --data "$data/full_python" --results "$results" --device "$device" --recipe full --seeds 0
"$python" scripts/06_train_unixcoder.py --data "$data/python800" --results "$results" --device "$device"
"$python" scripts/07_evaluate_python800.py --data "$data/python800" --results "$results" --device "$device"
"$python" scripts/08_complementarity.py --results "$results" --device "$device"
"$python" scripts/09_evaluate_downstream.py --data "$data" --results "$results" --device "$device"
"$python" scripts/10_make_tables_and_figures.py --results "$results"
