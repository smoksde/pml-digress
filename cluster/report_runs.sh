#!/bin/bash -l
#SBATCH --job-name=report_runs
#SBATCH --partition=gpu-teaching-2h
#SBATCH --gpus-per-node=0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
# lastly: figures and tables comparing up to 3 runs of the same dataset (loss curves, sample quality,
# test loss by t, denoising,...). 
#It only reads files, so run:
#   cluster/evaluate_test.sh for every run (and cluster/evaluate_baselines.sh first). 
#   Writes to:
#   outputs/report_assets/runs/ (override with --out), then zips outputs/report_assets/ (including data report of
#   cluster/report_dataset.sh, if present) to outputs/report_assets.zip.
# To start fresh, delete outputs/report_assets/ before running (do rm -rf outputs/report_assets).
# usage (from the repo root):
#   sbatch --account=<account> cluster/report_runs.sh <run_name_1> [<run_name_2> <run_name_3>] \
#       [--labels "<label1>" "<label2>" ...]
# Other arguments are passed to digress.cli.report_runs (--baselines, --out).
set -e

# run names -> outputs/runs/<name>
RUNS=()
while [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; do
    if [ ! -d "outputs/runs/$1" ]; then
        echo "no run folder outputs/runs/$1 (run from the repo root)" >&2
        exit 1
    fi
    RUNS+=("outputs/runs/$1")
    shift
done
if [ ${#RUNS[@]} -eq 0 ]; then
    echo "usage: cluster/report_runs.sh <run_name> [<run_name> ...] [--labels ...]" >&2
    exit 1
fi

export DATASETS_DATASET_DIR=/home/space/datasets/qm9_pyg
export MOSES_DIR=${MOSES_DIR:-/home/space/datasets/moses}

CONTAINER_ARGS=(
    --bind "$DATASETS_DATASET_DIR:$DATASETS_DATASET_DIR:ro"
    --bind "$MOSES_DIR:$MOSES_DIR:ro"
    "${CONTAINER:-$HOME/pml.sif}"
)

apptainer run "${CONTAINER_ARGS[@]}" \
    python -u -m digress.cli.report_runs "${RUNS[@]}" --out outputs/report_assets/runs "$@"


rm -f outputs/report_assets.zip
apptainer run "${CONTAINER_ARGS[@]}" \
    python -m zipfile -c outputs/report_assets.zip outputs/report_assets
echo "wrote outputs/report_assets.zip"
