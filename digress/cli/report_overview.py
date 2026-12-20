import argparse
from pathlib import Path

from digress.report.runs import baselines_for, load_run, overview_table
from digress.report.tables import format_table, write_tables


def main():
    parser = argparse.ArgumentParser(
        description="One table across milestones and datasets: the given runs against the prior and the valence "
                    "heuristic of their own dataset. Runs may come from different datasets.")
    parser.add_argument("runs", nargs="+", help="run directories, in the order the rows should appear")
    parser.add_argument("--out", required=True, help="the table is written to <out>/tables/")
    parser.add_argument("--evaluation",
                        help="comma-separated subfolders of a run holding further evaluation passes, largest "
                             "first, e.g. n25000,n10000; a run without any of them keeps its own test_results.json")
    parser.add_argument("--labels", nargs="+", help="display names for the runs, in the same order")
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.runs):
        parser.error("give one label per run")

    evaluations = args.evaluation.split(",") if args.evaluation else None
    runs = [load_run(path, label, evaluations) for path, label in zip(args.runs, args.labels or [None] * len(args.runs))]
    missing = [run["name"] for run in runs if not run["test"]]
    if missing:
        print("no test_results.json, skipped: " + ", ".join(missing))
    table = overview_table(runs, baselines_for)
    if table is None:
        parser.error("none of the runs has test_results.json")
    write_tables([table], Path(args.out), prefix="")
    print("\n".join(format_table(table)))
    print(f"\nwrote {Path(args.out) / 'tables' / f'{table.name}.tex'}")


if __name__ == "__main__":
    main()
