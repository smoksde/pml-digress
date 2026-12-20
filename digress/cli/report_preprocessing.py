import argparse
from pathlib import Path

from digress.report.filters import (
    composition_figure,
    composition_table,
    filter_table,
    milestone1_composition,
    milestone2_composition,
)
from digress.report.style import save
from digress.report.tables import format_table, write_tables


def main():
    parser = argparse.ArgumentParser(
        description="Preprocessing of Milestone 1 against the current pipeline: what each filter removes and how "
                    "that changes the element composition. Needs the qm9 cache and the raw PyTorch Geometric QM9.")
    parser.add_argument("--out", required=True, help="figures go to <out>/figures/, tables to <out>/tables/")
    parser.add_argument("--subset-size", type=int, help="qm9 subset of the current pipeline; default: the full cache")
    args = parser.parse_args()

    n_ms2, ms2 = milestone2_composition(args.subset_size)
    total, n_ms1, skipped, ms1 = milestone1_composition()
    print(f"Milestone 1 keeps {n_ms1:,} of {total:,} molecules ({100 * n_ms1 / total:.1f}%), "
          f"the current pipeline {n_ms2:,}")

    out = Path(args.out)
    tables = [filter_table(total, n_ms1, skipped), composition_table(ms1, ms2, n_ms1, n_ms2)]
    write_tables(tables, out, prefix="")
    save(composition_figure(ms1, ms2, n_ms1, n_ms2), out / "figures" / "preprocessing_composition.pdf")
    for table in tables:
        print("\n".join(format_table(table)) + "\n")
    print(f"wrote figures and tables to {out}")


if __name__ == "__main__":
    main()
