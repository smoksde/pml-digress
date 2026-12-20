import argparse
from pathlib import Path

from digress.report.compare import denoising_across_datasets, fit_vs_quality, nll_composition
from digress.report.runs import load_run
from digress.report.style import save


def main():
    parser = argparse.ArgumentParser(
        description="Figures across datasets: the runs are grouped by their dataset, and each group's "
                    "<model>_<dataset>_default is its reference point.")
    parser.add_argument("runs", nargs="+", help="run directories of any dataset; shell globs are convenient here")
    parser.add_argument("--out", required=True, help="figures go to <out>/figures/")
    args = parser.parse_args()

    groups = {}
    for path in args.runs:
        run = load_run(path)
        groups.setdefault(run["info"].key, []).append(run)
    datasets = []
    for label in sorted(groups, key=lambda key: (len(groups[key][0]["info"].atom_list), key)):
        runs = groups[label]
        base = next((run for run in runs if run["dir"].name.endswith("_default")), None)
        if base is None and len(runs) == 1:
            base = runs[0]  # a dataset with a single run is its own reference point
        if base is None:
            print(f"no default run for {label}, skipped")
            continue
        datasets.append((label, runs, base))
    if not datasets:
        parser.error("no dataset with a default run among the given runs")

    out = Path(args.out)
    for name, figure in (("fit_vs_quality", fit_vs_quality(datasets)),
                         ("nll_composition", nll_composition(datasets)),
                         ("denoising_across_datasets", denoising_across_datasets(datasets))):
        if figure is not None:
            save(figure, out / "figures" / f"{name}.pdf")
            print(f"wrote {out / 'figures' / f'{name}.pdf'}")


if __name__ == "__main__":
    main()
