#!/bin/bash
# Rebuilds every figure and table of the report into the data repository. Run from the repository root; the
# runs are read from the data repository and never written to.
#   scripts/build_report_assets.sh
#   RUNS=<dir> OUT=<dir> PREFIX=digress_qm9h scripts/build_report_assets.sh
set -e

PYTHON=${PYTHON:-python3}
RUNS=${RUNS:-../pml-data/outputs/runs}
OUT=${OUT:-../pml-data/outputs/report_assets}
PREFIX=${PREFIX:-digress_qm9h}
BASE="$RUNS/${PREFIX}_default"

THEMES=(
    "batch_size       batch_size_1024 batch_size_256"
    "capacity         hidden_dim_128 n_heads_4"
    "diffusion_steps  diffusion_steps_100 diffusion_steps_250"
    "features         no_extra_features no_molecular_features"
    "n_layers         n_layers_3 n_layers_5"
    "noise_model      node_index_features_true transition_uniform"
    "optimisation     lr_1e-4 lr_5e-4"
    "regularisation   edge_loss_weight_1.0 weight_decay_0"
    "repeat           sanity_check_60min"
)

[ -d "$BASE" ] || { echo "no base run at $BASE" >&2; exit 1; }

for entry in "${THEMES[@]}"; do
    # shellcheck disable=SC2086
    set -- $entry
    name=$1
    shift
    paths=("$BASE")
    for run in "$@"; do
        if [ -d "$RUNS/${PREFIX}_$run" ]; then
            paths+=("$RUNS/${PREFIX}_$run")
        else
            echo "skipping missing run ${PREFIX}_$run" >&2
        fi
    done
    echo "== $name: ${#paths[@]} runs"
    "$PYTHON" -m digress.cli.report_runs "${paths[@]}" --out "$OUT/$name" >/dev/null
done

echo "== sweep"
"$PYTHON" -m digress.cli.report_sweep "$RUNS/${PREFIX}"_* --base "${PREFIX}_default" --out "$OUT/sweep" >/dev/null

echo "== preprocessing"
"$PYTHON" -m digress.cli.report_preprocessing --out "$OUT/preprocessing" >/dev/null

echo "wrote $OUT"
