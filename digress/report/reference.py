"""Results the DiGress paper reports for QM9 and MOSES, next to ours.

The reference rows are kept verbatim as the paper prints them, including its error bars, so that no
rounding or unit conversion of ours can creep into them. Only our own row is computed from the runs.
"""

from digress.report.runs import metric
from digress.report.tables import Table

QM9_COLUMNS = ("Method", "NLL", "Valid", "Unique", "Training\ntime (h)")
QM9_REFERENCE = (
    ("Dataset", "--", "99.3", "100", "--"),
    ("DiGress (reference)", "69.6 $\\pm$ 1.5", "99.0 $\\pm$ 0.1", "96.2 $\\pm$ 0.1", "1.0"),
)
QM9_OURS = (("test_nll", 1, 1), ("validity", 100, 1), ("uniqueness", 100, 1))

MOSES_COLUMNS = ("Model", "Val $\\uparrow$", "Unique $\\uparrow$", "Novel $\\uparrow$",
                 "Filters $\\uparrow$", "FCD $\\downarrow$", "SNN $\\uparrow$", "Scaf $\\uparrow$")
MOSES_REFERENCE = (("DiGress (reference)", "85.7", "100", "95.0", "97.1", "1.19", "0.52", "14.8"),)
MOSES_OURS = (("validity", 100, 1), ("uniqueness", 100, 1), ("novelty", 100, 1),
              ("filters", 100, 1), ("fcd", 1, 2), ("snn", 1, 2), ("scaf", 100, 1))


def _value(run, key):
    distribution = run["test"].get("distribution") or {}
    return distribution[key] if key in distribution else metric(run, key)


def _our_row(run, label, columns):
    cells = []
    for key, scale, digits in columns:
        value = _value(run, key)
        cells.append("--" if value is None else f"{scale * value:.{digits}f}")
    return (label, *cells)


def _hours(run):
    rows = [row for row in run["metrics"] if "elapsed_min" in row]
    return f"{rows[-1]['elapsed_min'] / 60:.1f}" if rows else "--"


def qm9_comparison(run, label="Ours"):
    if not run["test"]:
        return None
    rows = [*QM9_REFERENCE, (*_our_row(run, label, QM9_OURS), _hours(run))]
    return Table(
        "paper_qm9",
        "Molecule generation on QM9 against the reference.",
        QM9_COLUMNS,
        rows,
        (),
        align="l" + "r" * (len(QM9_COLUMNS) - 1),
    )


def moses_comparison(run, label="Ours"):
    if not run["test"]:
        return None
    rows = [*MOSES_REFERENCE, _our_row(run, label, MOSES_OURS)]
    return Table(
        "paper_moses",
        "Molecule generation on MOSES against the reference.",
        MOSES_COLUMNS,
        rows,
        (),
        align="l" + "r" * (len(MOSES_COLUMNS) - 1),
    )
