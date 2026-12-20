#!/bin/bash -l
#SBATCH --job-name=prepare_data
#SBATCH --partition=gpu-teaching-2h
#SBATCH --gpus-per-node=0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
# Builds the dataset cache in outputs/cache/ from the MOSES csv files in $MOSES_DIR. No GPU is used; swap the
# partition / --gpus-per-node for a CPU partition if your account has one.
# $MOSES_DIR is mounted read-only, so it must already contain train.csv, test.csv and test_scaffolds.csv (header row
# with a SMILES column, as in the MOSES GitHub); the folder must exist, otherwise apptainer refuses to start.
# To let the code download the files instead, point MOSES_DIR to a writable folder, e.g.
#   MOSES_DIR=$PWD/moses_data sbatch ... (and drop the :ro from its --bind below).
# usage (from the repo root):
#   sbatch --account=<account> cluster/prepare_data.sh [--dataset moses] [--no-aromatic]
# MOSES keeps aromatic bonds as a 5th edge class by default (as the reference; cache moses_arom_cache.pt);
# --no-aromatic builds the kekulized cache (moses_cache.pt). qm9 / qm9h are kekulized unless --aromatic is given.
set -e

export DATASETS_DATASET_DIR=/home/space/datasets/qm9_pyg
export MOSES_DIR=${MOSES_DIR:-/home/space/datasets/moses}

apptainer run \
    --bind "$DATASETS_DATASET_DIR:$DATASETS_DATASET_DIR:ro" \
    --bind "$MOSES_DIR:$MOSES_DIR:ro" \
    "${CONTAINER:-$HOME/pml.sif}" \
    python -u -m digress.cli.prepare_data --workers "${SLURM_CPUS_PER_TASK:-4}" "$@"
