#!/bin/bash
# Test evaluation of the runs of a sweep: submits one cluster/evaluate_test.sh job per run that cluster/sweep.sh made
# (test CE / NLL, denoising metrics and sample quality -> outputs/runs/<run>/test_results.json). The run names come from
# the same sweeps file and options as the sweep, so use the same --dataset / --model / --sweeps / --only / --no-default.
#
# usage (from the repo root, on the login node; it calls sbatch, so do not wrap it in sbatch):
#   bash cluster/sweep_evaluate.sh --dataset qm9h [options] [-- extra evaluate_test arguments]
# There is no --account: sbatch takes the account from $SBATCH_ACCOUNT or your default SLURM account.
# options (those of cluster/sweep.sh select the runs):
#   --dataset D / --model M / --sweeps FILE / --only P[,P...] / --default / --no-default   as in cluster/sweep.sh
#   --checkpoint F    evaluate checkpoints/F (e.g. epoch_0420.pt) instead of last.pt; the same file name for every run
#   --force           evaluate runs that already have a test_results.json (it is overwritten)
#   --dry-run         print the sbatch commands, submit nothing
# Skipped with a message: runs without the checkpoint (not trained yet), runs whose training job is still queued or
# running (same job name in squeue), runs with a test_results.json (unless --force) and runs whose evaluation job is
# already queued or running. Arguments after "--" go to every evaluation, e.g. -- -n 2000 --by-t --no-distribution.
set -euo pipefail

FWD=()          # options handed to cluster/sweep.sh --list
CHECKPOINT=last.pt
FORCE=0
DRY=0
EXTRA=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset|--model|--sweeps|--only) FWD+=("$1" "$2"); shift 2 ;;
        --default|--no-default) FWD+=("$1"); shift ;;
        --checkpoint) CHECKPOINT=$2; shift 2 ;;
        --force) FORCE=1; shift ;;
        --dry-run) DRY=1; shift ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) sed -n '2,/^set -/{/^set -/!p}' "$0"; exit 0 ;;
        *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."
out=$(bash cluster/sweep.sh --list ${FWD[@]+"${FWD[@]}"})
mapfile -t NAMES <<< "$out"

ACTIVE=""; if [[ $DRY -eq 0 ]] && command -v squeue >/dev/null 2>&1; then ACTIVE=$(squeue -u "${USER:-$(id -un)}" -h -o %j || true); fi
CK=(); [[ "$CHECKPOINT" != last.pt ]] && CK=(--checkpoint "$CHECKPOINT")

echo "$([[ $DRY -eq 1 ]] && echo 'DRY RUN: ')${#NAMES[@]} runs in the sweep, checkpoint $CHECKPOINT"
n=0
for name in "${NAMES[@]}"; do
    dir=outputs/runs/$name
    if [[ ! -f "$dir/checkpoints/$CHECKPOINT" ]]; then echo "  $name: no checkpoints/$CHECKPOINT (not trained yet), skipped"; continue; fi
    if grep -qxF "$name" <<< "$ACTIVE"; then echo "  $name: still training (job queued or running), skipped"; continue; fi
    if grep -qxF "eval_$name" <<< "$ACTIVE"; then echo "  $name: evaluation already queued or running, skipped"; continue; fi
    if [[ -f "$dir/test_results.json" && $FORCE -eq 0 ]]; then echo "  $name: test_results.json exists, skipped (--force to redo)"; continue; fi
    cmd=(sbatch --parsable --job-name="eval_$name"
         cluster/evaluate_test.sh "$name" ${CK[@]+"${CK[@]}"} ${EXTRA[@]+"${EXTRA[@]}"})
    if [[ $DRY -eq 1 ]]; then echo "  ${cmd[*]}"
    else job=$("${cmd[@]}"); echo "  $name: job ${job%%;*}"; fi
    n=$((n + 1))
done
echo "$n evaluation job(s) $([[ $DRY -eq 1 ]] && echo 'would be ')submitted"
