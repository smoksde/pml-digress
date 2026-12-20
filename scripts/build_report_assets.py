import argparse
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from digress.report.runs import group_of, load_run

EVALUATION = "n25000,n10000"  # each run takes the largest of these it has


def run_cli(module, *args):
    subprocess.run([sys.executable, "-m", f"digress.cli.{module}", *map(str, args)],
                   check=True, stdout=subprocess.DEVNULL)


def groups(runs, base):
    found = defaultdict(list)
    for run in runs:
        if run is not base:
            found[group_of(run, base).replace(" ", "_").replace("/", "-")].append(run)
    return dict(sorted(found.items()))


def main():
    parser = argparse.ArgumentParser(
        description="Rebuilds every figure and table of the report into the data repository. Runs are grouped by the "
                    "dataset of their configuration and the sweep groups by what each run changes, so new runs and "
                    "new datasets need no change here.")
    parser.add_argument("--runs", type=Path, default=Path("../pml-data/outputs/runs"))
    parser.add_argument("--out", type=Path, default=Path("../pml-data/outputs/report_assets"))
    parser.add_argument("--milestone1", type=Path, default=Path("outputs/runs/gt_sub50k_b256_h256"))
    args = parser.parse_args()

    paths = sorted(path for path in args.runs.glob("*") if (path / "config.json").exists())
    if not paths:
        parser.error(f"no runs below {args.runs}")
    datasets = defaultdict(list)
    for path in paths:
        datasets[load_run(path)["info"].key].append(load_run(path))

    defaults = []
    # fewest atom types first, so the report reads from the simplest dataset to the richest
    order = sorted(datasets, key=lambda key: (len(datasets[key][0]["info"].atom_list), key))
    for dataset in order:
        runs = datasets[dataset]
        base = next((run for run in runs if run["dir"].name.endswith("_default")), None)
        if base is None and len(runs) == 1:
            base = runs[0]
        if base is None:
            print(f"== {dataset}: no default run and more than one run, skipped")
            continue
        defaults.append(base["dir"])
        out = args.out / dataset
        for name, members in groups(runs, base).items():
            print(f"== {dataset}/{name}: {len(members) + 1} runs")
            run_cli("report_runs", base["dir"], *(m["dir"] for m in members), "--out", out / name)
        print(f"== {dataset}/base")
        run_cli("report_runs", base["dir"], "--evaluation", EVALUATION, "--out", out / "base")
        if len(runs) > 1:
            print(f"== {dataset}/sweep")
            run_cli("report_sweep", *(r["dir"] for r in runs), "--base", base["dir"].name, "--out", out / "sweep")

    print("== overview")
    entries = []
    if args.milestone1.is_dir():
        entries.append((args.milestone1, "Graph transformer (MS1)"))
    else:
        print(f"  no milestone 1 run at {args.milestone1}, left out")
    entries += [(path, f"DiGress ({load_run(path)['info'].key.removesuffix('_arom')})") for path in defaults]
    run_cli("report_overview", *(path for path, _ in entries), "--evaluation", EVALUATION,
            "--labels", *(label for _, label in entries), "--out", args.out / "overview")

    print("== compare")
    if len(defaults) > 1:
        run_cli("report_compare", *paths, "--evaluation", EVALUATION, "--out", args.out / "compare")
    else:
        print("  needs more than one dataset, left out")

    print("== preprocessing")
    run_cli("report_preprocessing", "--out", args.out / "preprocessing")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
