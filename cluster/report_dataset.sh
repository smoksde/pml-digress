#!/bin/bash -l
#SBATCH --job-name=report_dataset
#SBATCH --partition=gpu-teaching-2h
#SBATCH --gpus-per-node=0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
# optional: scan of the raw QM9 data (moses?), split checks and data-quality (also locally possible)
# tables / figures. Writes to outputs/report_assets/data/ (override with --out).
# usage (from the repo root):
#   sbatch --account=<account> cluster/report_dataset.sh --subset-size 50000   # check the 50k training subset
#   sbatch --account=<account> cluster/report_dataset.sh                       # check the full-QM9 split 
# Other arguments are passed to digress.cli.report_dataset (--no-subset, --out). (-- moses?)
set -e

export DATASETS_DATASET_DIR=/home/space/datasets/qm9_pyg
export MOSES_DIR=${MOSES_DIR:-/home/space/datasets/moses}
export DATA_WORKERS=${SLURM_CPUS_PER_TASK:-4}

apptainer run \
    --bind "$DATASETS_DATASET_DIR:$DATASETS_DATASET_DIR:ro" \
    --bind "$MOSES_DIR:$MOSES_DIR:ro" \
    "${CONTAINER:-$HOME/pml.sif}" \
    python -u -m digress.cli.report_dataset --out outputs/report_assets/data "$@"
