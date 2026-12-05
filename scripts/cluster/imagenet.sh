#!/bin/bash
#SBATCH --job-name=imagenet-transfer
#SBATCH --array=0-3
#SBATCH --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=31G
#SBATCH --time=04:00:00
#SBATCH --output=results/imagenet/logs/%x-%A_%a.out

set -euo pipefail

usage() {
    echo "Usage: bash scripts/cluster/imagenet.sh setup | check | submit ACCOUNT"
}

fail() { echo "$*" >&2; exit 1; }

action=${1:-}
case "$action" in
    setup|check|submit) cd "$(dirname "$0")/../.." ;;
    worker) cd "${2:?Missing checkout path}" ;;  # Slurm runs a copy of this file.
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

data=${IMAGENET_DATA:-/datashare/imagenet/ILSVRC2012}
checkpoint=${IMAGENET_CHECKPOINT:-results/models/simsiam-full-seed0/backbone.pt}
subset=data/imagenet/1percent.txt
digest=71e82a48ba78252683ae334c4d019ebd5c6e855b9599c1389fbe83eb9549cf17
devkit=ILSVRC2012_devkit_t12/data
entry=scripts/11_imagenet_transfer.py
conditions=(random-linear shadow-linear random-finetune shadow-finetune)

module load StdEnv/2023 python/3.12
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

verify_list() {
    printf '%s  %s\n' "$digest" "$1" | sha256sum --check --status
}

if [[ "$action" == setup ]]; then
    if [[ ! -x .venv/bin/python ]]; then
        virtualenv --no-download .venv
    fi
    .venv/bin/python -m pip install --no-index torch torchvision timm scipy
    if ! verify_list "$subset" 2>/dev/null; then
        mkdir -p "$(dirname "$subset")"
        tmp=$(mktemp "${subset}.XXXXXX")
        trap 'rm -f "$tmp"' EXIT
        revision=383d4143fd8cf7879ae10f1046a9baeb753ff438
        curl -fsSL --retry 3 "https://raw.githubusercontent.com/google-research/simclr/$revision/imagenet_subsets/1percent.txt" -o "$tmp"
        verify_list "$tmp" || fail "Unexpected SimCLR 1% list checksum."
        mv "$tmp" "$subset"
    fi
    echo "ImageNet transfer environment and 1% list ready."
    exit 0
fi

[[ -x .venv/bin/python ]] || fail "Run bash scripts/cluster/imagenet.sh setup first."
verify_list "$subset" || fail "Run setup to get the published SimCLR 1% list."
[[ -s "$checkpoint" && -r "$checkpoint" ]] || fail "Missing readable backbone: $checkpoint"
read -r first < "$subset"
[[ -r "$data/train/${first%%_*}/$first" ]] || fail "Cannot read ImageNet training images under $data/train. Check Nibi ImageNet access or set IMAGENET_DATA."

validation="$data/validation"
[[ -d "$validation" ]] || validation="$data/val"
archive="$data/ILSVRC2012_img_val.tar"
if [[ -r "$archive" && -r "$data/$devkit/meta.mat" && -r "$data/$devkit/ILSVRC2012_validation_ground_truth.txt" ]]; then
    validation_archive=true
else
    validation_archive=false
    [[ -d "$validation" && -r "$validation" ]] || fail "Missing ImageNet validation images under $data."
    if [[ -f "$validation/ILSVRC2012_val_00000001.JPEG" ]]; then
        [[ -r "$data/$devkit/meta.mat" && -r "$data/$devkit/ILSVRC2012_validation_ground_truth.txt" ]] || fail "Flat validation images need the labels in $data/$devkit."
    fi
fi

case "$action" in
    check|submit)
        .venv/bin/python "$entry" --help >/dev/null
        echo "Ready: $data, $checkpoint, $(wc -l < "$subset") training filenames."
        if [[ "$action" == submit ]]; then
            [[ $# == 2 ]] || { usage >&2; exit 2; }
            mkdir -p results/imagenet/logs
            sbatch --account="$2" --chdir="$PWD" scripts/cluster/imagenet.sh worker "$PWD"
        fi
        ;;
    worker)
        condition=${conditions[SLURM_ARRAY_TASK_ID]}
        output="results/imagenet/1pct/$condition"
        mkdir -p "$output"
        exec 9>"$output/.lock"
        flock -n 9 || fail "Another job is running $condition."

        stage="${SLURM_TMPDIR:?}/imagenet"
        mkdir -p "$stage/train" "$stage/validation"
        echo "Staging SimCLR's 1% training split and ImageNet validation for $condition."
        awk -F_ '{print $1 "/" $0}' "$subset" |
            rsync -rL --files-from=- "$data/train/" "$stage/train/"
        if "$validation_archive"; then
            tar -xf "$archive" -C "$stage/validation"
        else
            cp -RL "$validation/." "$stage/validation/"
        fi
        if [[ -f "$stage/validation/ILSVRC2012_val_00000001.JPEG" ]]; then
            mkdir -p "$stage/$devkit"
            cp -L "$data/$devkit/"{meta.mat,ILSVRC2012_validation_ground_truth.txt} "$stage/$devkit/"
        fi

        export OMP_NUM_THREADS=1
        exec .venv/bin/python -u "$entry" --data "$stage" --checkpoint "$checkpoint" \
            --condition "$condition" --subset 1pct --subset-list "$subset" \
            --output "$output" --device cuda --workers "$((SLURM_CPUS_PER_TASK - 1))"
        ;;
esac
