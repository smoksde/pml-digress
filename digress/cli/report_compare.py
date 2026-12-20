import argparse
from pathlib import Path

from digress.report.compare import (budget_table, denoising_across_datasets, epochs_vs_cost,
                                    fit_vs_quality, nll_composition, uniqueness_vs_samples)
from digress.report.runs import load_run
from digress.report.style import save
from digress.report.tables import format_table, write_tables


def main():
    parser = argparse.ArgumentParser(
        description="Figures across datasets: the runs are grouped by their dataset, and each group's "
                    "<model>_<dataset>_default is its reference point.")
    parser.add_argument("runs", nargs="+", help="run directories of any dataset; shell globs are convenient here")
    parser.add_argument("--out", required=True, help="figures go to <out>/figures/")
    parser.add_argument("--evaluation",
                        help="subfolder of a run holding a second evaluation pass, e.g. n10000; runs without it "
                             "keep their own test_results.json")
    args = parser.parse_args()

    groups = {}
    for path in args.runs:
        run = load_run(path, evaluation=args.evaluation)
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
                         ("denoising_across_datasets", denoising_across_datasets(datasets)),
                         ("epochs_vs_cost", epochs_vs_cost(datasets)),
                         ("uniqueness_vs_samples", uniqueness_vs_samples(datasets))):
        if figure is not None:
            save(figure, out / "figures" / f"{name}.pdf")
            print(f"wrote {out / 'figures' / f'{name}.pdf'}")
    table = budget_table(datasets)
    if table is not None:
        write_tables([table], out, prefix="")
        print("\n".join(format_table(table)))
        print(f"\nwrote {out / 'tables' / f'{table.name}.tex'}")


if __name__ == "__main__":
    main()
