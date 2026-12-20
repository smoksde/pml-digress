#!/bin/bash
# One-factor-at-a-time hyperparameter sweep: submits one cluster/train.sh job per (parameter, value) listed in a sweeps
# file (default cluster/sweeps.txt). Every run starts from the defaults of the model / dataset and changes ONLY that
# parameter, and goes to outputs/runs/<model>_<dataset>_<parameter>_<value> (e.g. digress_qm9_batch_size_256).
# Also submits the all-defaults run <model>_<dataset>_default as the reference point (--no-default skips it).
#
# usage (from the repo root, on the login node; it calls sbatch, so do not wrap it in sbatch):
#   bash cluster/sweep.sh --dataset qm9 [options] [-- extra train args for EVERY run]
# There is no --account: sbatch takes the account from $SBATCH_ACCOUNT or your default SLURM account.
# options:
#   --dataset D       qm9 (default) | qm9h | moses
#   --model M         digress (default) or another model of the registry
#   --sweeps FILE     parameters and values (default cluster/sweeps_<dataset>.txt, else cluster/sweeps.txt)
#   --only P[,P...]   only these parameters (and no default run unless --default is given)
#   --default         also submit the default run together with --only
#   --no-default      do not submit the default run
#   --max-minutes M   wall time per job before it saves last.pt and exits (default 65, for longer than 2h adjust train.sh)
#   --dry-run         print the sbatch commands, submit nothing
#   --list            print the run names of the sweep, one per line (used by cluster/sweep_evaluate.sh), submit nothing
# Every run gets one job of --max-minutes; re-running this script resumes the runs from last.pt for another job.
# Re-running is safe: a run whose job is still queued or running (same job name in squeue) is skipped, the others resume
# from last.pt. Flags after "--" (e.g. -- --extra-features all --molecular-features) are added to every run inclusing the
# default one, and are not part of the run name. Don't pass additional flags for default run (config.py defaults)
set -euo pipefail

DATASET=qm9
MODEL=digress
SWEEPS=""
ONLY=""
DEFAULT=auto
MAX_MINUTES=${MAX_MINUTES:-65}
DRY=0
LIST=0
COMMON=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset) DATASET=$2; shift 2 ;;
        --model) MODEL=$2; shift 2 ;;
        --sweeps) SWEEPS=$2; shift 2 ;;
        --only) ONLY=$2; shift 2 ;;
        --default) DEFAULT=yes; shift ;;
        --no-default) DEFAULT=no; shift ;;
        --max-minutes) MAX_MINUTES=$2; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --list) LIST=1; shift ;;
        --) shift; COMMON=("$@"); break ;;
        -h|--help) sed -n '2,/^set -/{/^set -/!p}' "$0"; exit 0 ;;
        *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -z "$SWEEPS" ]]; then SWEEPS=cluster/sweeps_$DATASET.txt; [[ -f "$SWEEPS" ]] || SWEEPS=cluster/sweeps.txt; fi
[[ -f "$SWEEPS" ]] || { echo "sweeps file $SWEEPS not found" >&2; exit 2; }

# flags of digress.cli.train that may be swept (the others are set by --dataset / --model or are not hyperparameters)
SWEEPABLE=" subset-size aromatic diffusion-steps transition optimizer weight-decay hidden-dim n-layers n-heads dropout
 extra-features molecular-features node-index-features epochs lr batch-size seed edge-loss-weight grad-clip
 val-interval val-by-t sample-interval eval-samples val-size "
BOOL_OPTIONAL=" aromatic val-by-t "          # --x / --no-x
BOOL_FLAG=" molecular-features node-index-features "   # --x only
in_list() { [[ " $(echo $2) " == *" $1 "* ]]; }

# ---- parse and validate the whole file before submitting anything ----
NAMES=()    # run names
ARGS=()     # train flags of each run, as one string (values never contain spaces)
SEEN=" "
while IFS= read -r line || [[ -n "$line" ]]; do
    line=${line%%#*}; line=${line//$'\r'/}
    read -r -a f <<< "$line" || true
    [[ ${#f[@]} -eq 0 ]] && continue
    param=${f[0]//_/-}
    in_list "$param" "$SWEEPABLE" || { echo "$SWEEPS: '$param' is not a sweepable flag of digress.cli.train" >&2; exit 2; }
    [[ ${#f[@]} -ge 2 ]] || { echo "$SWEEPS: '$param' has no values" >&2; exit 2; }
    if [[ -n "$ONLY" && ",${ONLY//_/-}," != *",$param,"* ]]; then continue; fi
    for value in "${f[@]:1}"; do
        if in_list "$param" "$BOOL_OPTIONAL" || in_list "$param" "$BOOL_FLAG"; then
            case "$value" in
                true) arg="--$param" ;;
                false) if in_list "$param" "$BOOL_OPTIONAL"; then arg="--no-$param"
                       else echo "skipping $param false: that is the default" >&2; continue; fi ;;
                *) echo "$SWEEPS: $param takes true or false, not '$value'" >&2; exit 2 ;;
            esac
        else
            arg="--$param $value"
        fi
        name="${MODEL}_${DATASET}_${param//-/_}_${value//[^A-Za-z0-9.-]/_}"
        if [[ "$SEEN" == *" $name "* ]]; then echo "duplicate run $name, skipped" >&2; continue; fi
        SEEN+="$name "
        NAMES+=("$name"); ARGS+=("$arg")
    done
done < "$SWEEPS"

if [[ "$DEFAULT" == auto ]]; then [[ -z "$ONLY" ]] && DEFAULT=yes || DEFAULT=no; fi
if [[ "$DEFAULT" == yes ]]; then NAMES=("${MODEL}_${DATASET}_default" "${NAMES[@]+"${NAMES[@]}"}"); ARGS=("" "${ARGS[@]+"${ARGS[@]}"}"); fi
[[ ${#NAMES[@]} -gt 0 ]] || { echo "no runs to submit" >&2; exit 2; }
if [[ $LIST -eq 1 ]]; then printf '%s\n' "${NAMES[@]}"; exit 0; fi

mkdir -p logs
ACTIVE=""; if [[ $DRY -eq 0 ]] && command -v squeue >/dev/null 2>&1; then ACTIVE=$(squeue -u "${USER:-$(id -un)}" -h -o %j || true); fi

echo "$([[ $DRY -eq 1 ]] && echo 'DRY RUN: ')${#NAMES[@]} runs, model $MODEL, dataset $DATASET, one job of $MAX_MINUTES min each"
for i in "${!NAMES[@]}"; do
    name=${NAMES[$i]}; read -r -a extra <<< "${ARGS[$i]}" || true
    if grep -qxF "$name" <<< "$ACTIVE"; then echo "  $name: already queued or running, skipped"; continue; fi
    cmd=(sbatch --parsable --job-name="$name"
         cluster/train.sh "$name" "$MODEL" --dataset "$DATASET" ${extra[@]+"${extra[@]}"}
         --max-minutes "$MAX_MINUTES" ${COMMON[@]+"${COMMON[@]}"})
    if [[ $DRY -eq 1 ]]; then echo "  ${cmd[*]}"
    else out=$("${cmd[@]}"); echo "  $name: job ${out%%;*}"; fi
done
