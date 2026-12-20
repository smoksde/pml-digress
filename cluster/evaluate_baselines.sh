#!/bin/bash -l
#SBATCH --job-name=evaluate_baselines
#SBATCH --partition=gpu-teaching-2h
#SBATCH --gpus-per-node=0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
# Optiononal
# Once per dataset (variant), again after data changes: non-learned baselines, with 16 drawn
# samples each (img). Writes baseline_results.json and <baseline>.png to outputs/baselines/<dataset>[_sub<N>][_arom]/.
# Give the !!same!! --dataset / --subset-size / --aromatic args as the training run (moses uses aromatic by default): report_runs looks for the baselines in the
# folder matching the run's settings and silently leaves them out of the comparison table if they are not there.
# usage (from the repo root):
#   sbatch --account=<account> cluster/evaluate_baselines.sh --subset-size 50000     # QM9 50k (Milestone1 data)
#   sbatch --account=<account> cluster/evaluate_baselines.sh                         # full QM9 run
#   sbatch --account=<account> cluster/evaluate_baselines.sh --dataset moses         # moses dataset
# Other arguments are passed to digress.cli.evaluate_baselines (-n, --ref, --seed, --out).
set -e

export DATASETS_DATASET_DIR=/home/space/datasets/qm9_pyg
export MOSES_DIR=${MOSES_DIR:-/home/space/datasets/moses}
export DATA_WORKERS=${SLURM_CPUS_PER_TASK:-4}

apptainer run \
    --bind "$DATASETS_DATASET_DIR:$DATASETS_DATASET_DIR:ro" \
    --bind "$MOSES_DIR:$MOSES_DIR:ro" \
    "${CONTAINER:-$HOME/pml.sif}" \
    python -u -m digress.cli.evaluate_baselines --image "$@"
