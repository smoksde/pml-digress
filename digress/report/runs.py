"""
changes: and also for cli/report_runs.py: dataset is read from run's config.json. Recall summary and fail table built from info.
"""

import csv
import json
import math
from pathlib import Path

import torch
from matplotlib.lines import Line2D
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from digress.data.dataset import get_dataset, subsample
from digress.data.info import get_info
from digress.evaluation.metrics import failure_breakdown, relaxed_smiles
from digress.evaluation.similarity import FP_BITS, FP_RADIUS, THRESHOLDS, nearest_similarity, similarity_summary
from digress.report.logger import renamed_old_columns
from digress.report.molecules import show
from digress.report.style import CLASS_COLORS, FULL_WIDTH, HALF_WIDTH, INK_2, MUTED, SERIES, figure
from digress.report.tables import Table


def load_run(path, label=None):
    path = Path(path)

    def rows(name):
        if not (path / name).exists():
            return []
        with open(path / name) as f:
            return [{k: float(v) for k, v in renamed_old_columns(r).items() if v != ""} for r in csv.DictReader(f)]

    # loss names of older versions (val_loss, val_t*, test_loss, ...) are read as their _ce names
    test = path / "test_results.json"
    config = json.loads((path / "config.json").read_text())
    info = get_info(config.get("dataset", "qm9"), config.get("aromatic", False))  # M1 configs: QM9
    return {"dir": path, "name": label or path.name, "config": config, "info": info,
            "metrics": rows("metrics.csv"), "samples": rows("samples.csv"),
            "test": renamed_old_columns(json.loads(test.read_text())) if test.exists() else None}


def _xkey(rows):
    return "step" if rows and "epoch" not in rows[0] else "epoch"


def _xlabel(runs, table):
    keys = {_xkey(run[table]) for run in runs if run[table]}
    return " / ".join(sorted(keys)) or "epoch"


def _col(rows, key):
    x = _xkey(rows)
    return [r[x] for r in rows if key in r], [r[key] for r in rows if key in r]


def _colors(runs):
    if len(runs) > len(SERIES):
        raise ValueError(f"compare at most {len(SERIES)} runs per report so colours stay distinguishable")
    return SERIES[: len(runs)]


def loss_curves(runs):
    fig, axes = figure(FULL_WIDTH, 2.0, 1, 4, sharex=True)
    colors = _colors(runs)
    for run, color in zip(runs, colors):
        for ax, part in zip(axes[:3], ("loss", "atom", "bond")):
            ax.plot(*_col(run["metrics"], f"train_{part}_ce"), color=color, lw=1.0, alpha=0.45)
            # train_eval pass switched off (digress.training.loop); older runs still have the column
            # ax.plot(*_col(run["metrics"], f"train_eval_{part}_ce"), color=color, ls="--")
            ax.plot(*_col(run["metrics"], f"val_{part}_ce"), color=color)
        rows = [r for r in run["metrics"] if "val_nll" in r]
        full = [r for r in rows if r.get("val_full", 1)]
        subset = [r for r in rows if not r.get("val_full", 1)]
        axes[3].plot(*_col(full, "val_nll"), color=color, marker="o", ms=2)
        if subset:
            axes[3].plot(*_col(subset, "val_nll"), color=color, ls="none", marker="o", ms=2, alpha=0.3)
    titles = ("Total loss (CE)", "Atom loss (CE)", "Bond loss (CE)", "Val NLL (nats / molecule)")
    for ax, title in zip(axes, titles):
        ax.set(title=title, xlabel=_xlabel(runs, "metrics"))
        ax.grid(True, axis="y")
    # one legend below the four panels (a single panel is too narrow for it): a colour per run, then the line styles
    handles = [Line2D([], [], color=color, label=run["name"]) for run, color in zip(runs, colors)]
    handles += [Line2D([], [], color=INK_2, label="solid: validation"),
                Line2D([], [], color=INK_2, lw=1.0, alpha=0.45, label="faint: train (running)")]
    axes[3].text(0.98, 0.98, "faint: val subset", transform=axes[3].transAxes, ha="right", va="top", fontsize=6,
                 color=INK_2)
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), 3))
    return fig


SAMPLE_PANELS = (("valid_connected", "Valid and connected"), ("validity", "Valid (RDKit)"),
                 ("connected", "Connected"), ("novelty", "Novelty"), ("vun", "Valid, unique, novel"),
                 ("bonds_per_mol", "Bonds per molecule"), ("tv_atom_types", "Atom types: TV"),
                 ("tv_bond_types", "Bond types: TV"), ("tv_valence", "Valences: TV"))
SHARES = {"valid_connected", "validity", "connected", "novelty", "vun"}


def sample_quality(runs):
    if not any(r["samples"] for r in runs):
        return None
    fig, axes = figure(FULL_WIDTH, 4.6, 3, 3, sharex=True)
    for run, color in zip(runs, _colors(runs)):
        for ax, (key, _) in zip(axes.flat, SAMPLE_PANELS):
            ax.plot(*_col(run["samples"], key), color=color, marker="o", label=run["name"])
            if key == "bonds_per_mol" and run["config"].get("train_bonds_per_mol"):
                ax.axhline(run["config"]["train_bonds_per_mol"], color=INK_2, lw=0.8, ls="--")
    for i, (ax, (key, title)) in enumerate(zip(axes.flat, SAMPLE_PANELS)):
        ax.set_title(title)
        ax.grid(True, axis="y")
        if key in SHARES:
            ax.set_ylim(0, 1.05)
        if i >= 6:
            ax.set_xlabel(_xlabel(runs, "samples"))
    if len(runs) > 1:
        axes.flat[0].legend()
    fig.tight_layout()
    return fig


def _test_samples(run):
    path = run["dir"] / "test_samples.pt"
    if "test_samples" not in run and path.exists():
        run["test_samples"] = torch.load(path, weights_only=False)
        run["breakdown"] = failure_breakdown(**run["test_samples"], info=run["info"])
    return run.get("test_samples")


def _tested(runs, key):
    return [r for r in runs if r["test"] and key in r["test"]]

def _test_ts(run):
    """Diffusion steps of a run's test CE by t (each run its own, the levels changed between the versions)!"""
    return [int(k[1:]) for k in run["test"]["per_entry_reference"] if f"test_{k}_ce" in run["test"]]


def test_loss_by_t(runs):
    # runs evaluated with --by-t only (the test CE by t is off by default now as well !)
    tested = [run for run in _tested(runs, "per_entry_reference") if _test_ts(run)]
    if not tested:
        return None
    ref = tested[0]["test"]
    fig, ax = figure(HALF_WIDTH * 1.2, 2.2)
    for run, color in zip(tested, _colors(tested)):
        ts = _test_ts(run)
        ax.plot(ts, [run["test"][f"test_t{t}_ce"] for t in ts], color=color, marker="o", label=run["name"])
    ax.plot([int(k[1:]) for k in ref["per_entry_reference"]], list(ref["per_entry_reference"].values()), color=INK_2,
            lw=1.0, ls="--", label="per-entry only")
    ax.axhline(ref["marginal_floor"], color=MUTED, lw=1, ls=":", label="predict marginals")
    ax.set(xlabel="diffusion step t (higher = noisier)", ylabel="test loss (CE)")
    ax.grid(True, axis="y")
    ax.legend()
    return fig


def _recall_panels(info):
    """(part, [(class index, label)]) per panel. Every bond type except "none", every atom type
    (H included for qm9h !)."""
    return (("bonds", list(enumerate(info.bond_labels))[1:]), ("atoms", list(enumerate(info.atom_list))))

def _recall_curve(bins, part, i):
    """Recall of class i per t-bin; NaN (gap) where test molecules had no entry of that class.
    Results written before `support` was recorded are plotted as they are"""
    curve = []
    for b in bins.values():
        support = b[part].get("support")
        curve.append(b[part]["recall"][i] if support is None or support[i] > 0 else float("nan"))
    return curve

def denoising_recall(runs):
    tested = _tested(runs, "denoising")
    if not tested:
        return None
    panels = _recall_panels(tested[0]["info"])
    if max(len(classes) for _, classes in panels) > len(CLASS_COLORS):
        raise ValueError(f"denoising_recall: more classes than the {len(CLASS_COLORS)} colors of CLASS_COLORS")
    fig, axes = figure(FULL_WIDTH, 2.4, 1, 2, sharey=True)
    for ax, (part, classes) in zip(axes, panels):
        for run, ls in zip(tested, ("-", "--", ":")):
            bins = run["test"]["denoising"]
            mids = [sum(int(x) for x in k[1:].split("-")) / 2 for k in bins]
            for (i, label), color in zip(classes, CLASS_COLORS):
                ax.plot(mids, _recall_curve(bins, part, i), color=color, ls=ls, marker="o",
                        label=label if ls == "-" else None)
        ax.set(xlabel="diffusion step t", title=f"{part.capitalize()}: recall per class")
        ax.grid(True, axis="y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=len(classes), handlelength=1.2,
                  handletextpad=0.4, columnspacing=0.9)   # in class order 1 per
    axes[0].set(ylabel="recall", ylim=(0, 1.05))
    if len(tested) > 1:
        fig.suptitle("  ".join(f"{s}: {r['name']}" for s, r in zip(("solid", "dashed", "dotted"), tested)),
                     fontsize=6.5, color=INK_2)
    fig.tight_layout()
    return fig


FIGURES = (loss_curves, sample_quality, test_loss_by_t, denoising_recall)


def failure_table(runs):
    tested = [run for run in runs if _test_samples(run) is not None]
    if not tested:
        return None
    if len({run["info"].atom_list for run in tested}) > 1:
        raise ValueError("failure_table: runs use different datasets; report them separately")
    rows = [(run["name"], *("-" if math.isnan(v) else f"{100 * v:.1f}" for v in run["breakdown"]["violation_rate"].values()))
            for run in tested]
    return Table("valence_failures", "Generated atoms whose bond-order sum exceeds the neutral valence, by element (%).",
                 ("Run", *tested[0]["info"].atom_list), rows, ("From the samples drawn by digress.cli.evaluate_test.",))


def failure_examples(run, outfile, k=16):
    samples = _test_samples(run)
    if samples is None:
        return False
    idx = [i for i, ok in enumerate(run["breakdown"]["valid"]) if not ok][:k]
    if idx:
        show(samples["atoms"][idx], samples["adj"][idx], samples["mask"][idx], outfile=outfile, info=run["info"])
    return bool(idx)


REFERENCE_EXAMPLES = 5000
_REFERENCE_FPS = {}


def _morgan(mols):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    return [generator.GetFingerprint(mol) for mol in mols]


def reference_fingerprints(run, reference_size=REFERENCE_EXAMPLES):
    config = run["config"]
    key = (config.get("dataset", "qm9"), config.get("subset_size"), config.get("aromatic", False), reference_size)
    if key not in _REFERENCE_FPS:
        data = get_dataset(*key[:3])
        idx = subsample(data.test_idx, reference_size).tolist()
        mols = (Chem.MolFromSmiles(data.smiles[i]) for i in idx if data.smiles[i])
        _REFERENCE_FPS[key] = _morgan([mol for mol in mols if mol is not None])
    return _REFERENCE_FPS[key]


def generated_smiles(run):
    path = run["dir"] / "test_samples.smi"
    if path.exists():
        return [line.split("\t")[0].strip() or None for line in path.read_text().splitlines()]
    samples = _test_samples(run)
    if samples is None:
        return None
    return [relaxed_smiles(a, b, m, run["info"])
            for a, b, m in zip(samples["atoms"], samples["adj"], samples["mask"])]


def nearest_reference_similarity(run, reference_fps=None):
    smiles = generated_smiles(run)
    if smiles is None:
        return None, None
    keep = [(i, mol) for i, mol in ((i, Chem.MolFromSmiles(s)) for i, s in enumerate(smiles) if s) if mol is not None]
    if not keep:
        return None, None
    sims = nearest_similarity(_morgan([mol for _, mol in keep]),
                              reference_fps if reference_fps is not None else reference_fingerprints(run))
    return [i for i, _ in keep], sims


def similarity_table(runs, reference_fps=None):
    rows = []
    for run in runs:
        _, sims = nearest_reference_similarity(run, reference_fps)
        if sims is None:
            continue
        summary = similarity_summary(sims)
        rows.append((run["name"], str(len(sims)), _fmt(summary["median"]), _fmt(summary["q90"]),
                     *(f"{100 * summary[t][1]:.1f}" for t in THRESHOLDS)))
    if not rows:
        return None
    return Table("similarity", "Tanimoto similarity of each generated molecule to its nearest test molecule.",
                 ("Run", "Molecules", "Median", "q90", *(f"$\\geq$ {t}" for t in THRESHOLDS)), rows,
                 (f"Morgan fingerprints, radius {FP_RADIUS}, {FP_BITS} bits, against up to {REFERENCE_EXAMPLES} test "
                  "molecules. Only molecules with a SMILES are counted. The last column is the share of exact "
                  "fingerprint matches and therefore an indicator of memorisation, not of quality.",))


def quality_examples(run, out_dir, k=8, reference_fps=None):
    samples = _test_samples(run)
    if samples is None:
        return []
    valid, sims = nearest_reference_similarity(run, reference_fps)
    groups = {}
    if valid:
        order = sorted(range(len(valid)), key=lambda j: -sims[j].item())
        middle = (len(order) - k) // 2
        groups["best"] = [(valid[j], sims[j].item()) for j in order[:k]]
        groups["median"] = [(valid[j], sims[j].item()) for j in order[middle:middle + k]]
    invalid = [i for i, ok in enumerate(run["breakdown"]["valid"]) if not ok][:k]
    if invalid:
        groups["worst"] = [(i, None) for i in invalid]
    written = []
    for group, picked in groups.items():
        idx = [i for i, _ in picked]
        legends = ["invalid" if s is None else f"{s:.2f}" for _, s in picked]
        outfile = Path(out_dir) / f"{group}_{run['dir'].name}.pdf"
        show(samples["atoms"][idx], samples["adj"][idx], samples["mask"][idx], outfile=outfile,
             ncols=min(k, 8), legends=legends, info=run["info"])
        written.append(outfile)
    return written


def load_baselines(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


COMPARISON = (("validity", "Valid"), ("uniqueness", "Unique"), ("atm_stable", "Atom stable"),
              ("mol_stable", "Mol stable"))
DISTRIBUTION = (("vun", "VUN"), ("novelty", "Novel"), ("relaxed_validity", "Valid rel."),
                ("uniqueness_relaxed", "Unique rel."), ("novelty_relaxed", "Novel rel."),
                ("tv_n_atoms", "TV size"), ("tv_atom_types", "TV atoms"), ("tv_bond_types", "TV bonds"),
                ("tv_valence", "TV valence"))


def _fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _metrics(source, metrics):
    return tuple(_fmt(source.get(key)) for key, _ in metrics)


def _sample_sizes(tested, baselines):
    sizes = sorted({run["test"]["samples"]["n"] for run in tested} | ({baselines["n"]} if baselines else set()))
    return " / ".join(f"{n:,}" for n in sizes)


def comparison_table(runs, baselines=None):
    tested = [run for run in runs if run["test"]]
    rows = [(run["name"], _fmt(run["test"].get("epoch"), 0), _fmt(run["test"].get("test_loss_ce")),
             _fmt(run["test"].get("test_nll"), 2), *_metrics(run["test"]["samples"], COMPARISON))
            for run in tested]
    if baselines and baselines["reference"] == "test":
        rows += [(b["name"], "-", "-", "-", *_metrics(b, COMPARISON)) for b in baselines["baselines"].values()]
    if not rows:
        return None
    return Table("test_comparison",
                 f"Sample quality on the test split, {_sample_sizes(tested, baselines)} samples per generator.",
                 ("Generator", "Epochs", "Test CE", "Test NLL", *(label for _, label in COMPARISON)), rows,
                 ("Models use their final weights (last.pt), as the reference tests after training. Runs stop on a "
                  "wall-time budget, so the epochs reached differ between configurations and are reported alongside. "
                  "Test CE: training loss; test NLL: variational bound, nats per molecule, lower is better. Validity, "
                  "uniqueness and atom / molecule stability follow Table 6 of the reference.",))


def distribution_table(runs, baselines=None):
    tested = [run for run in runs if run["test"]]
    rows = [(run["name"], *_metrics(run["test"]["samples"], DISTRIBUTION)) for run in tested]
    if baselines and baselines["reference"] == "test":
        rows += [(b["name"], *_metrics(b, DISTRIBUTION)) for b in baselines["baselines"].values()]
    if not rows:
        return None
    return Table("test_distribution",
                 f"Distribution match and relaxed sample quality, {_sample_sizes(tested, baselines)} samples per "
                 "generator.",
                 ("Generator", *(label for _, label in DISTRIBUTION)), rows,
                 ("VUN: valid, connected, unique and novel. The relaxed variants allow a +1 formal charge on N, S and "
                  "O and keep the largest fragment, as the reference implementation does. TV: total variation distance "
                  "to the test molecules (0 = identical).",))


SWEEP_METRICS = (("test_nll", "Test NLL", "$\\Delta$ NLL", 2), ("validity", "Valid", "$\\Delta$ Valid", 3),
                 ("atm_stable", "Atom stable", "$\\Delta$ Atom", 3), ("mol_stable", "Mol stable", "$\\Delta$ Mol", 3))


def _value(run, key):
    test = run["test"]
    return test["samples"].get(key) if key in test["samples"] else test.get(key)


def _short_labels(names):
    prefix = names[0]
    for name in names[1:]:
        while not name.startswith(prefix):
            prefix = prefix[:-1]
    prefix = prefix[: prefix.rfind("_") + 1]
    return {name: name[len(prefix):] or name for name in names}


def sweep_table(runs, base):
    tested = [run for run in runs if run["test"]]
    if base not in tested:
        return None
    labels = _short_labels([run["name"] for run in tested])

    def row(run):
        cells = [labels[run["name"]] + (" (base)" if run is base else ""), _fmt(run["test"].get("epoch"), 0)]
        for key, _, _, digits in SWEEP_METRICS:
            value, reference = _value(run, key), _value(base, key)
            delta = "-" if run is base or value is None or reference is None else f"{value - reference:+.{digits}f}"
            cells += [_fmt(value, digits), delta]
        return tuple(cells)

    def effect(run):
        value, reference = _value(run, "test_nll"), _value(base, "test_nll")
        return -abs(value - reference) if value is not None and reference is not None else 0.0

    rows = [row(base)] + [row(run) for run in sorted((r for r in tested if r is not base), key=effect)]
    header = ("Run", "Epochs")
    for _, value_label, delta_label, _digits in SWEEP_METRICS:
        header += (value_label, delta_label)
    return Table("sweep_summary", "One-factor-at-a-time sweep against the reference configuration.", header, rows,
                 ("Each run changes a single parameter of the base; all others are at their defaults. Rows are "
                  "ordered by the absolute change in test NLL. Runs stop on a wall-time budget, so the epochs reached "
                  "differ and are reported alongside.",))
