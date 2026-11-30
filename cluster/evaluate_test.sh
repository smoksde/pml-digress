#!/bin/bash -l
#SBATCH --job-name=evaluate_test
#SBATCH --partition=gpu-teaching-2h
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint="80gb"
#SBATCH --output=logs/%x_%j.out
# Per run, after ran cluster/train.sh: test loss, denoising metrics and sample quality of the best (/last)
# checkpoint. Writes test_results.json, test_samples.pt and test_samples.smi into outputs/runs/<run_name>/.
# Use a GPU partition.The DiGress paper evaluates 10000 samples for QM9 and 25000 for MOSES (default -n is 1000 for faster run / testing).
# Usage (from the repo root):
#   sbatch --account=<account> cluster/evaluate_test.sh <run_name> [-n 10000] [--checkpoint last.pt] [...]
# Other arguments are passed to digress.cli.evaluate_test (--max-test, --reference-size, --no-distribution, ...).
set -e

RUN_NAME=${1:?usage: cluster/evaluate_test.sh <run_name> [evaluate_test arguments]}
shift
CHECKPOINT=best.pt
if [ "$1" = "--checkpoint" ]; then
    CHECKPOINT=$2
    shift 2
fi
CKPT_PATH="outputs/runs/$RUN_NAME/checkpoints/$CHECKPOINT"
if [ ! -f "$CKPT_PATH" ]; then
    echo "no checkpoint $CKPT_PATH (run cluster/train.sh first, from the repo root)" >&2
    exit 1
fi

export DATASETS_DATASET_DIR=/home/space/datasets/qm9_pyg
export MOSES_DIR=${MOSES_DIR:-/home/space/datasets/moses}

apptainer run --nv \
    --bind "$DATASETS_DATASET_DIR:$DATASETS_DATASET_DIR:ro" \
    --bind "$MOSES_DIR:$MOSES_DIR:ro" \
    "${CONTAINER:-$HOME/pml.sif}" \
    python -u -m digress.cli.evaluate_test "$CKPT_PATH" "$@"
