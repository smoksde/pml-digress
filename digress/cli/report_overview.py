import argparse
from pathlib import Path

from digress.config import BASELINES_DIR
from digress.report.runs import load_baselines, load_run, overview_table
from digress.report.tables import format_table, write_tables


def resolve_baselines(run):
    config = run["config"]
    subset = config.get("subset_size", 50000 if "dataset" not in config else None)
    key = run["info"].key
    for path in (BASELINES_DIR / (key + (f"_sub{subset}" if subset else "")) / "baseline_results.json",
                 BASELINES_DIR / key / "baseline_results.json",
                 BASELINES_DIR / "baseline_results.json"):
        if path.exists():
            return load_baselines(path)
    return None


def main():
    parser = argparse.ArgumentParser(
        description="One table across milestones and datasets: the given runs against the prior and the valence "
                    "heuristic of their own dataset. Runs may come from different datasets.")
    parser.add_argument("runs", nargs="+", help="run directories, in the order the rows should appear")
    parser.add_argument("--out", required=True, help="the table is written to <out>/tables/")
    parser.add_argument("--labels", nargs="+", help="display names for the runs, in the same order")
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.runs):
        parser.error("give one label per run")

    runs = [load_run(path, label) for path, label in zip(args.runs, args.labels or [None] * len(args.runs))]
    missing = [run["name"] for run in runs if not run["test"]]
    if missing:
        print("no test_results.json, skipped: " + ", ".join(missing))
    table = overview_table(runs, resolve_baselines)
    if table is None:
        parser.error("none of the runs has test_results.json")
    write_tables([table], Path(args.out), prefix="")
    print("\n".join(format_table(table)))
    print(f"\nwrote {Path(args.out) / 'tables' / f'{table.name}.tex'}")


if __name__ == "__main__":
    main()
