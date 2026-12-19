import argparse
from pathlib import Path

from digress.report.runs import load_run, sweep_table
from digress.report.tables import format_table, write_tables


def main():
    parser = argparse.ArgumentParser(
        description="Summary table of a one-factor-at-a-time sweep: every run against the base, no figures and no "
                    "limit on the number of runs (unlike digress.cli.report_runs).")
    parser.add_argument("runs", nargs="+", help="run directories; shell globs are convenient here")
    parser.add_argument("--base", required=True, help="name or path of the run used as the reference point")
    parser.add_argument("--out", required=True, help="tables are written to <out>/tables/")
    args = parser.parse_args()

    runs = [load_run(path) for path in args.runs]
    base_name = Path(args.base).name
    base = next((run for run in runs if run["dir"].name == base_name), None)
    if base is None:
        parser.error(f"base run {base_name!r} is not among the given runs")
    skipped = [run["name"] for run in runs if not run["test"]]
    if skipped:
        print("no test_results.json, skipped: " + ", ".join(skipped))

    table = sweep_table(runs, base)
    if table is None:
        parser.error("the base run has no test_results.json")
    out = Path(args.out)
    write_tables([table], out, prefix="")
    print("\n".join(format_table(table)))
    print(f"\nwrote {out / 'tables' / f'{table.name}.tex'}")


if __name__ == "__main__":
    main()
