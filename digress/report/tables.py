import re
from dataclasses import dataclass
from pathlib import Path


WIDE = 6  # from this many columns on, a table is set smaller and with tighter columns


@dataclass
class Table:
    name: str
    caption: str
    header: tuple
    rows: list
    notes: tuple = ()
    align: str = ""  # LaTeX column specification; the default left-aligns the first column and right-aligns the rest


def fmt_n(x):
    return f"{x:,}"


def fmt_pct(share):
    return f"{100 * share:.1f}%"


def fmt_count(n, share):
    return f"{fmt_n(n)} ({fmt_pct(share)})"


def format_table(table, indent="  "):
    cells = [tuple(str(c).replace("\n", " ") for c in table.header), *table.rows]
    widths = [max(len(str(r[i])) for r in cells) for i in range(len(table.header))]
    numeric = [i > 0 and all(str(r[i])[:1] in "0123456789+-(." for r in table.rows) for i in range(len(widths))]
    return [indent + "  ".join(str(c).rjust(w) if numeric[i] else str(c).ljust(w)
                               for i, (c, w) in enumerate(zip(r, widths))) for r in cells]


_ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
            "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", ">": r"\textgreater{}",
            "<": r"\textless{}"}


def escape(text):
    out = []
    for chunk in re.split(r"(\$[^$]*\$)", str(text)):  # math stays verbatim
        if len(chunk) > 1 and chunk.startswith("$") and chunk.endswith("$"):
            out.append(chunk)
            continue
        parts = re.split(r"\^(\d)", chunk)  # "a0^3": odd entries become superscripts
        out.append("".join(f"\\textsuperscript{{{p}}}" if i % 2 else "".join(_ESCAPES.get(c, c) for c in p)
                           for i, p in enumerate(parts)))
    return "".join(out)


def header_cell(text):
    """A header may carry newlines; they become a stacked, multi-line column title."""
    lines = str(text).split("\n")
    return escape(text) if len(lines) == 1 else "\\shortstack{" + "\\\\".join(map(escape, lines)) + "}"


def table_to_latex(t, prefix="qm9-"):
    align = t.align or "l" + "r" * (len(t.header) - 1)
    size = ["\\footnotesize", "\\setlength{\\tabcolsep}{4pt}"] if len(t.header) > WIDE else []
    lines = ["\\begin{table}[ht]", "\\centering", *size, f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             " & ".join(map(header_cell, t.header)) + " \\\\", "\\midrule",
             *(" & ".join(map(escape, row)) + " \\\\" for row in t.rows), "\\bottomrule", "\\end{tabular}",
             f"\\caption{{{escape(' '.join((t.caption, *t.notes)))}}}", f"\\label{{tab:{prefix}{t.name}}}", "\\end{table}", ""]
    return "\n".join(lines)


def write_tables(tables, out_dir, prefix="qm9-"):
    out = Path(out_dir) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for t in tables:
        if t is not None:
            (out / f"{t.name}.tex").write_text(table_to_latex(t, prefix))
