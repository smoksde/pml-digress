import argparse
from pathlib import Path

from digress.config import BASELINES_DIR
from digress.report.runs import (denoising_floor, effect_sizes, learning_curves, load_baselines, load_run,
                                 noise_floor, quality_vs_cost, sweep_table, validity_vs_stability)
from digress.report.style import save
from digress.report.tables import format_table, write_tables


def main():
    parser = argparse.ArgumentParser(
        description="Summary of a one-factor-at-a-time sweep: a table and an effect-size figure of every run against "
                    "the base, without the three-run limit of digress.cli.report_runs.")
    parser.add_argument("runs", nargs="+", help="run directories; shell globs are convenient here")
    parser.add_argument("--base", required=True, help="name or path of the run used as the reference point")
    parser.add_argument("--out", required=True, help="tables are written to <out>/tables/")
    parser.add_argument("--baselines", type=Path, help="baseline_results.json; default: as in report_runs")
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
    floor, pair = noise_floor(runs)
    if pair:
        print(f"noise floor from the identically configured runs {pair[0]} and {pair[1]}: "
              + "  ".join(f"{k} {v:.4f}" for k, v in floor.items()))
    if args.baselines is None:
        config = runs[0]["config"]
        sub = config.get("subset_size", 50000 if "dataset" not in config else None)
        args.baselines = BASELINES_DIR / (runs[0]["info"].key + (f"_sub{sub}" if sub else "")) / "baseline_results.json"
    baselines = load_baselines(args.baselines)
    for name, figure in (("effect_sizes", effect_sizes(runs, base, floor)),
                         ("learning_curves", learning_curves(runs, base)),
                         ("quality_vs_cost", quality_vs_cost(runs, base)),
                         ("denoising_floor", denoising_floor(runs, base)),
                         ("validity_vs_stability", validity_vs_stability(runs, baselines))):
        if figure is not None:
            save(figure, out / "figures" / f"{name}.pdf")
            print(f"wrote {out / 'figures' / f'{name}.pdf'}")
    print("\n".join(format_table(table)))
    print(f"\nwrote {out / 'tables' / f'{table.name}.tex'}")


if __name__ == "__main__":
    main()
