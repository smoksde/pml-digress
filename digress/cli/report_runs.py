import argparse
from pathlib import Path

from digress.report.style import save_figures
from digress.report.tables import format_table, write_tables
from digress.evaluation.denoising import denoising_table
from digress.report.runs import (FIGURES, baseline_table, baselines_for, benchmark_table, comparison_table,
                                 distribution_table,
                                 failure_examples, failure_table, load_baselines, load_run, quality_examples,
                                 similarity_table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--baselines", type=Path,
                        help="baseline_results.json from digress.cli.evaluate_baselines (skipped if missing); default: "
                             "outputs/baselines/<dataset of the first run>/baseline_results.json")
    parser.add_argument("--evaluation",
                        help="comma-separated subfolders of a run holding further evaluation passes, largest "
                             "first, e.g. n25000,n10000; a run without any of them keeps its own test_results.json")
    parser.add_argument("--labels", nargs="+", help="display names for the runs, in the same order")
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.runs):
        parser.error("give one label per run")
    evaluations = args.evaluation.split(",") if args.evaluation else None
    runs = [load_run(p, label, evaluations) for p, label in zip(args.runs, args.labels or [None] * len(args.runs))]
    baselines = load_baselines(args.baselines) if args.baselines else baselines_for(runs[0])
    out = Path(args.out)
    save_figures(FIGURES, runs, out)
    tables = [comparison_table(runs, baselines), distribution_table(runs, baselines),
              baseline_table(runs, baselines), benchmark_table(runs), similarity_table(runs),
              failure_table(runs)]
    for run in runs:
        failure_examples(run, out / "figures" / f"failures_{run['dir'].name}.pdf")
        quality_examples(run, out / "figures")
        if run["test"] and "denoising" in run["test"]:
            table = denoising_table(run["test"]["denoising"], run["info"].bond_labels)
            table.name, table.caption = f"denoising_{run['dir'].name}", f"{table.caption[:-1]}: {run['name']}."
            tables.append(table)
    write_tables(tables, out, prefix="")
    for table in filter(None, tables):
        print("\n".join(format_table(table)) + "\n")
    print(f"\nwrote figures and tables to {out}")


if __name__ == "__main__":
    main()
