#!/bin/bash -l
#SBATCH --job-name=train
#SBATCH --partition=gpu-teaching-2h
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --constraint="80gb|40gb"
#SBATCH --output=logs/%x_%j.out
# usage (from the repo root):
#   sbatch --account=<account> --job-name=gt_10k \
#       cluster/train.sh gt_10k simple_graph_transformer [--epochs 100 ...]
#   sbatch --account=<account> --job-name=digress_qm9 \
#       cluster/train.sh digress_qm9 digress --dataset qm9 --epochs 1000 --max-minutes 110
#   QM9 with explicit hydrogens (29 atoms max, 7 layers by default):
#   sbatch --account=<account> --job-name=digress_qm9h \
#       cluster/train.sh digress_qm9h digress --dataset qm9h --epochs 2000 --max-minutes 110
# --epochs is the total of the run (default: as in the reference); intervals (--val-interval etc.) are now epochs
# For question of efficiently re-train once new samples become available?
#   --> resubmit with the same run name resumes from `last.pt`
# MOSES dataset: build the cache once with cluster/prepare_data.sh before the training, either on repo root or maybe /home/space/datasets/ ?
#Using all extra feat.´and molecular feat (so same as in paper: qm9 validity 0.99 reached after ~30mins, so set --max-minutes 35, qm9h: ~59 mins for 0.95 as paper, so set --max-minutes 65
# moses:6 epochs + started epoch not done, 5h on a100 40gb (mig40 SLURM gpu) -- can be resumed, will do later ?)
set -e

export DATASETS_DATASET_DIR=/home/space/datasets/qm9_pyg
export MOSES_DIR=${MOSES_DIR:-/home/space/datasets/moses}

export DATA_WORKERS=${SLURM_CPUS_PER_TASK:-4}

apptainer run --nv \
    --bind "$DATASETS_DATASET_DIR:$DATASETS_DATASET_DIR:ro" \
    --bind "$MOSES_DIR:$MOSES_DIR:ro" \
    "${CONTAINER:-$HOME/pml.sif}" \
    python -u -m digress.cli.train \
        --run-name "$1" \
        --model "$2" \
        "${@:3}"
