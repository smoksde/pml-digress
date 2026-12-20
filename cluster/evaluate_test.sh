#!/bin/bash -l
#SBATCH --job-name=evaluate_test
#SBATCH --partition=gpu-teaching-2h
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --constraint="80gb|40gb"
#SBATCH --output=logs/%x_%j.out
# Per run, after ran cluster/train.sh: test CE, test NLL, denoising metrics and sample quality of the
# final weights (last.pt, as the reference implementation tests right after training; --checkpoint epoch_XXXX.pt
# picks one of the top-5 val-NLL checkpoints instead). Writes test_results.json, test_samples.pt and test_samples.smi
# into outputs/runs/<run_name>/.
# - Use a GPU partition, the digress paper's values are used as -n defaults 10000 (QM9) / 25000 (MOSES).
# usage (from the repo root):
#   sbatch --account=<account> cluster/evaluate_test.sh <run_name> [--checkpoint epoch_0420.pt] [-n 1000] [...]
# Other arguments are passed to digress.cli.evaluate_test (--max-test, --reference-size, --no-distribution, --by-t, ...).
# WHEN EVALUATING MOSES::
#OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 sbatch --account=<account> --mem=32G cluster/evaluate_test.sh digress_moses -n 2048 --max-test 20000 --reference-size 20000
# for QM9 maybe also reduce -n from the default 10k, --max-test --reference-size ? --timing now first (qm9h and moses)
set -e

RUN_NAME=${1:?usage: cluster/evaluate_test.sh <run_name> [evaluate_test arguments]}
shift
CHECKPOINT=last.pt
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
export DATA_WORKERS=${SLURM_CPUS_PER_TASK:-4}

apptainer run --nv \
    --bind "$DATASETS_DATASET_DIR:$DATASETS_DATASET_DIR:ro" \
    --bind "$MOSES_DIR:$MOSES_DIR:ro" \
    "${CONTAINER:-$HOME/pml.sif}" \
    python -u -m digress.cli.evaluate_test "$CKPT_PATH" "$@"
