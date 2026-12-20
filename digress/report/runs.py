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

from digress.config import BASELINES_DIR
from digress.data.dataset import get_dataset, subsample
from digress.data.info import get_info
from digress.evaluation.metrics import failure_breakdown, relaxed_smiles
from digress.evaluation.similarity import (
    FP_BITS,
    FP_RADIUS,
    THRESHOLDS,
    nearest_similarity,
    similarity_summary,
)
from digress.report.logger import renamed_old_columns
from digress.report.molecules import show
from digress.report.style import (
    CLASS_COLORS,
    RUN_COLORS,
    FULL_WIDTH,
    HALF_WIDTH,
    INK_2,
    MUTED,
    SERIES,
    figure,
)
from digress.report.tables import Table


def baselines_for(run):
    """The prior and heuristic measured on the same data as the run: a subset run keeps its own file (and the flat
    layout of Milestone 1), a run on the full dataset takes the directory of its dataset."""
    config = run["config"]
    subset = config.get("subset_size", 50000 if "dataset" not in config else None)
    key = run["info"].key
    if subset:
        candidates = (BASELINES_DIR / f"{key}_sub{subset}" / "baseline_results.json",
                      BASELINES_DIR / "baseline_results.json")
    else:
        candidates = (BASELINES_DIR / key / "baseline_results.json",)
    return next((load_baselines(path) for path in candidates if path.exists()), None)


def load_run(path, label=None, evaluation=None):
    """`evaluation` names subfolders of the run that hold their own test_results.json and samples, as written by a
    further evaluation pass with a different sample count. The first one that exists wins, so a list ordered from
    the largest sample count down lets every run contribute its best evaluation; the run folder itself is the
    fallback. A single name may be given as a string."""
    path = Path(path)
    names = [evaluation] if isinstance(evaluation, str) else list(evaluation or ())
    eval_dir = next((path / name for name in names if (path / name).is_dir()), path)

    def rows(name):
        if not (path / name).exists():
            return []
        with open(path / name) as f:
            return [
                {k: float(v) for k, v in renamed_old_columns(r).items() if v != ""}
                for r in csv.DictReader(f)
            ]

    # loss names of older versions (val_loss, val_t*, test_loss, ...) are read as their _ce names
    test = eval_dir / "test_results.json"
    config = json.loads((path / "config.json").read_text())
    info = get_info(
        config.get("dataset", "qm9"), config.get("aromatic", False)
    )  # M1 configs: QM9
    return {
        "dir": path,
        "eval_dir": eval_dir,
        "name": label or path.name,
        "config": config,
        "info": info,
        "metrics": rows("metrics.csv"),
        "samples": rows("samples.csv"),
        "test": (
            renamed_old_columns(json.loads(test.read_text())) if test.exists() else None
        ),
    }


def _xkey(rows):
    return "step" if rows and "epoch" not in rows[0] else "epoch"


def _xlabel(runs, table):
    keys = {_xkey(run[table]) for run in runs if run[table]}
    return " / ".join(sorted(keys)) or "epoch"


def _col(rows, key):
    x = _xkey(rows)
    return [r[x] for r in rows if key in r], [r[key] for r in rows if key in r]


def _colors(runs):
    if len(runs) > len(RUN_COLORS):
        raise ValueError(
            f"compare at most {len(RUN_COLORS)} runs per report so colours stay distinguishable"
        )
    return RUN_COLORS[: len(runs)]


def loss_curves(runs):
    fig, axes = figure(FULL_WIDTH, 2.0, 1, 4, sharex=True)
    colors = _colors(runs)
    for run, color in zip(runs, colors):
        for ax, part in zip(axes[:3], ("loss", "atom", "bond")):
            ax.plot(
                *_col(run["metrics"], f"train_{part}_ce"),
                color=color,
                lw=1.0,
                alpha=0.45,
            )
            # train_eval pass switched off (digress.training.loop); older runs still have the column
            # ax.plot(*_col(run["metrics"], f"train_eval_{part}_ce"), color=color, ls="--")
            ax.plot(*_col(run["metrics"], f"val_{part}_ce"), color=color)
        rows = [r for r in run["metrics"] if "val_nll" in r]
        full = [r for r in rows if r.get("val_full", 1)]
        subset = [r for r in rows if not r.get("val_full", 1)]
        axes[3].plot(*_col(full, "val_nll"), color=color, marker="o", ms=2)
        if subset:
            axes[3].plot(
                *_col(subset, "val_nll"),
                color=color,
                ls="none",
                marker="o",
                ms=2,
                alpha=0.3,
            )
    titles = (
        "Total loss (CE)",
        "Atom loss (CE)",
        "Bond loss (CE)",
        "Val NLL per molecule",
    )
    for ax, title in zip(axes, titles):
        ax.set(title=title, xlabel=_xlabel(runs, "metrics"))
        ax.grid(True, axis="y")
    # one legend below the four panels (a single panel is too narrow for it): a colour per run, then the line styles
    handles = [
        Line2D([], [], color=color, label=run["name"])
        for run, color in zip(runs, colors)
    ]
    handles += [
        Line2D([], [], color=INK_2, label="solid: validation"),
        Line2D([], [], color=INK_2, lw=1.0, alpha=0.45, label="faint: train (running)"),
    ]
    axes[3].text(
        0.98,
        0.98,
        "faint: val subset",
        transform=axes[3].transAxes,
        ha="right",
        va="top",
        fontsize=6,
        color=INK_2,
    )
    fig.tight_layout()
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(len(handles), 3),
    )
    return fig


SAMPLE_PANELS = (
    ("valid_connected", "Valid and connected"),
    ("validity", "Valid (RDKit)"),
    ("connected", "Connected"),
    ("novelty", "Novelty"),
    ("vun", "Valid, unique, novel"),
    ("bonds_per_mol", "Bonds per molecule"),
    ("tv_atom_types", "Atom types: TV"),
    ("tv_bond_types", "Bond types: TV"),
    ("tv_valence", "Valences: TV"),
)
SHARES = {"valid_connected", "validity", "connected", "novelty", "vun"}


def sample_quality(runs):
    if not any(r["samples"] for r in runs):
        return None
    fig, axes = figure(FULL_WIDTH, 4.6, 3, 3, sharex=True)
    for run, color in zip(runs, _colors(runs)):
        for ax, (key, _) in zip(axes.flat, SAMPLE_PANELS):
            ax.plot(
                *_col(run["samples"], key), color=color, marker="o", label=run["name"]
            )
            if key == "bonds_per_mol" and run["config"].get("train_bonds_per_mol"):
                ax.axhline(
                    run["config"]["train_bonds_per_mol"], color=INK_2, lw=0.8, ls="--"
                )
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
    path = run["eval_dir"] / "test_samples.pt"
    if "test_samples" not in run and path.exists():
        run["test_samples"] = torch.load(path, weights_only=False)
        run["breakdown"] = failure_breakdown(**run["test_samples"], info=run["info"])
    return run.get("test_samples")


def _tested(runs, key):
    return [r for r in runs if r["test"] and key in r["test"]]


def _test_ts(run):
    """Diffusion steps of a run's test CE by t (each run its own, the levels changed between the versions)!"""
    return [
        int(k[1:])
        for k in run["test"]["per_entry_reference"]
        if f"test_{k}_ce" in run["test"]
    ]


def test_loss_by_t(runs):
    # runs evaluated with --by-t only (the test CE by t is off by default now as well !)
    tested = [run for run in _tested(runs, "per_entry_reference") if _test_ts(run)]
    if not tested:
        return None
    ref = tested[0]["test"]
    fig, ax = figure(HALF_WIDTH * 1.2, 2.2)
    for run, color in zip(tested, _colors(tested)):
        ts = _test_ts(run)
        ax.plot(
            ts,
            [run["test"][f"test_t{t}_ce"] for t in ts],
            color=color,
            marker="o",
            label=run["name"],
        )
    ax.plot(
        [int(k[1:]) for k in ref["per_entry_reference"]],
        list(ref["per_entry_reference"].values()),
        color=INK_2,
        lw=1.0,
        ls="--",
        label="per-entry only",
    )
    ax.axhline(
        ref["marginal_floor"], color=MUTED, lw=1, ls=":", label="predict marginals"
    )
    ax.set(xlabel="diffusion step t (higher = noisier)", ylabel="test loss (CE)")
    ax.grid(True, axis="y")
    ax.legend()
    return fig


def _recall_panels(info):
    """(part, [(class index, label)]) per panel. Every bond type except "none", every atom type
    (H included for qm9h !)."""
    return (
        ("bonds", list(enumerate(info.bond_labels))[1:]),
        ("atoms", list(enumerate(info.atom_list))),
    )


def _recall_curve(bins, part, i):
    """Recall of class i per t-bin; NaN (gap) where test molecules had no entry of that class.
    Results written before `support` was recorded are plotted as they are"""
    curve = []
    for b in bins.values():
        support = b[part].get("support")
        curve.append(
            b[part]["recall"][i] if support is None or support[i] > 0 else float("nan")
        )
    return curve


DENOISING_RECALL_RUNS = 3


def denoising_recall(runs):
    tested = _tested(runs, "denoising")
    if not tested:
        return None
    dropped = [run["name"] for run in tested[DENOISING_RECALL_RUNS:]]
    tested = tested[:DENOISING_RECALL_RUNS]
    panels = _recall_panels(tested[0]["info"])
    if max(len(classes) for _, classes in panels) > len(CLASS_COLORS):
        raise ValueError(
            f"denoising_recall: more classes than the {len(CLASS_COLORS)} colors of CLASS_COLORS"
        )
    fig, axes = figure(FULL_WIDTH, 2.4, 1, 2, sharey=True)
    for ax, (part, classes) in zip(axes, panels):
        for run, ls in zip(tested, ("-", "--", ":")):
            bins = run["test"]["denoising"]
            mids = [sum(int(x) for x in k[1:].split("-")) / 2 for k in bins]
            for (i, label), color in zip(classes, CLASS_COLORS):
                ax.plot(
                    mids,
                    _recall_curve(bins, part, i),
                    color=color,
                    ls=ls,
                    marker="o",
                    label=label if ls == "-" else None,
                )
        ax.set(
            xlabel="diffusion step t", title=f"{part.capitalize()}: recall per class"
        )
        ax.grid(True, axis="y")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.25),
            ncol=len(classes),
            handlelength=1.2,
            handletextpad=0.4,
            columnspacing=0.9,
        )  # in class order 1 per
    axes[0].set(ylabel="recall", ylim=(0, 1.05))
    if len(tested) > 1:
        legend = "  ".join(f"{s}: {r['name']}" for s, r in zip(("solid", "dashed", "dotted"), tested))
        if dropped:
            legend += "   (not shown: " + ", ".join(dropped) + ")"
        fig.suptitle(legend, fontsize=6.5, color=INK_2)
    fig.tight_layout()
    return fig


FIGURES = (loss_curves, sample_quality, test_loss_by_t, denoising_recall)


def failure_table(runs):
    tested = [run for run in runs if _test_samples(run) is not None]
    if not tested:
        return None
    if len({run["info"].atom_list for run in tested}) > 1:
        raise ValueError(
            "failure_table: runs use different datasets; report them separately"
        )
    rows = [
        (
            run["name"],
            *(
                "-" if math.isnan(v) else f"{100 * v:.1f}"
                for v in run["breakdown"]["violation_rate"].values()
            ),
        )
        for run in tested
    ]
    return Table(
        "valence_failures",
        "Generated atoms whose bond-order sum exceeds the neutral valence, by element (%).",
        ("Run", *tested[0]["info"].atom_list),
        rows,
        ("From the samples drawn by digress.cli.evaluate_test.",),
    )


def failure_examples(run, outfile, k=16):
    samples = _test_samples(run)
    if samples is None:
        return False
    idx = [i for i, ok in enumerate(run["breakdown"]["valid"]) if not ok][:k]
    if idx:
        show(
            samples["atoms"][idx],
            samples["adj"][idx],
            samples["mask"][idx],
            outfile=outfile,
            info=run["info"],
        )
    return bool(idx)


REFERENCE_EXAMPLES = 5000
_REFERENCE_FPS = {}


def _morgan(mols):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS, fpSize=FP_BITS
    )
    return [generator.GetFingerprint(mol) for mol in mols]


def reference_fingerprints(run, reference_size=REFERENCE_EXAMPLES):
    config = run["config"]
    key = (
        config.get("dataset", "qm9"),
        config.get("subset_size"),
        config.get("aromatic", False),
        reference_size,
    )
    if key not in _REFERENCE_FPS:
        data = get_dataset(*key[:3])
        idx = subsample(data.test_idx, reference_size).tolist()
        mols = (Chem.MolFromSmiles(data.smiles[i]) for i in idx if data.smiles[i])
        _REFERENCE_FPS[key] = _morgan([mol for mol in mols if mol is not None])
    return _REFERENCE_FPS[key]


def generated_smiles(run):
    path = run["eval_dir"] / "test_samples.smi"
    if path.exists():
        return [
            line.split("\t")[0].strip() or None
            for line in path.read_text().splitlines()
        ]
    samples = _test_samples(run)
    if samples is None:
        return None
    return [
        relaxed_smiles(a, b, m, run["info"])
        for a, b, m in zip(samples["atoms"], samples["adj"], samples["mask"])
    ]


def nearest_reference_similarity(run, reference_fps=None):
    smiles = generated_smiles(run)
    if smiles is None:
        return None, None
    keep = [
        (i, mol)
        for i, mol in ((i, Chem.MolFromSmiles(s)) for i, s in enumerate(smiles) if s)
        if mol is not None
    ]
    if not keep:
        return None, None
    sims = nearest_similarity(
        _morgan([mol for _, mol in keep]),
        reference_fps if reference_fps is not None else reference_fingerprints(run),
    )
    return [i for i, _ in keep], sims


def similarity_table(runs, reference_fps=None):
    rows = []
    for run in runs:
        _, sims = nearest_reference_similarity(run, reference_fps)
        if sims is None:
            continue
        summary = similarity_summary(sims)
        rows.append(
            (
                run["name"],
                str(len(sims)),
                _fmt(summary["median"]),
                _fmt(summary["q90"]),
                *(f"{100 * summary[t][1]:.1f}" for t in THRESHOLDS),
            )
        )
    if not rows:
        return None
    return Table(
        "similarity",
        "Tanimoto similarity of each generated molecule to its nearest test molecule.",
        ("Run", "Molecules", "Median", "q90", *(f"$\\geq$ {t}" for t in THRESHOLDS)),
        rows,
        (
            f"Morgan fingerprints, radius {FP_RADIUS}, {FP_BITS} bits, against up to {REFERENCE_EXAMPLES} test "
            "molecules. Only molecules with a SMILES are counted. The last column is the share of exact "
            "fingerprint matches and therefore an indicator of memorisation, not of quality.",
        ),
    )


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
        groups["median"] = [
            (valid[j], sims[j].item()) for j in order[middle : middle + k]
        ]
    invalid = [i for i, ok in enumerate(run["breakdown"]["valid"]) if not ok][:k]
    if invalid:
        groups["worst"] = [(i, None) for i in invalid]
    written = []
    for group, picked in groups.items():
        idx = [i for i, _ in picked]
        legends = ["invalid" if s is None else f"{s:.2f}" for _, s in picked]
        outfile = Path(out_dir) / f"{group}_{run['dir'].name}.pdf"
        show(
            samples["atoms"][idx],
            samples["adj"][idx],
            samples["mask"][idx],
            outfile=outfile,
            ncols=min(k, 8),
            legends=legends,
            info=run["info"],
        )
        written.append(outfile)
    return written


def load_baselines(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


COMPARISON = (
    ("validity", "Valid"),
    ("uniqueness", "Unique"),
    ("atm_stable", "Atom\nstable"),
    ("mol_stable", "Mol\nstable"),
)
DISTRIBUTION = (
    ("vun", "VUN"),
    ("novelty", "Novel"),
    ("relaxed_validity", "Valid\nrel."),
    ("uniqueness_relaxed", "Unique\nrel."),
    ("novelty_relaxed", "Novel\nrel."),
    ("tv_n_atoms", "TV\nsize"),
    ("tv_atom_types", "TV\natoms"),
    ("tv_bond_types", "TV\nbonds"),
    ("tv_valence", "TV\nvalence"),
)


def _fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _metrics(source, metrics):
    return tuple(_fmt(source.get(key)) for key, _ in metrics)


def _sample_sizes(tested, baselines):
    sizes = sorted(
        {run["test"]["samples"]["n"] for run in tested}
        | ({baselines["n"]} if baselines else set())
    )
    return " / ".join(f"{n:,}" for n in sizes)


def comparison_table(runs, baselines=None):
    tested = [run for run in runs if run["test"]]
    rows = [
        (
            run["name"],
            _fmt(run["test"].get("epoch"), 0),
            _fmt(run["test"].get("test_loss_ce")),
            _fmt(run["test"].get("test_nll"), 2),
            *_metrics(run["test"]["samples"], COMPARISON),
        )
        for run in tested
    ]
    if baselines and baselines["reference"] == "test":
        rows += [
            (b["name"], "-", "-", "-", *_metrics(b, COMPARISON))
            for b in baselines["baselines"].values()
        ]
    if not rows:
        return None
    return Table(
        "test_comparison",
        f"Sample quality on the test split, {_sample_sizes(tested, baselines)} samples per generator.",
        (
            "Generator",
            "Epochs",
            "Test\nCE",
            "Test\nNLL",
            *(label for _, label in COMPARISON),
        ),
        rows,
        (
            "Models use their final weights (last.pt), as the reference tests after training. Runs stop on a "
            "wall-time budget, so the epochs reached differ between configurations and are reported alongside. "
            "Test CE: training loss; test NLL: variational bound, nats per molecule, lower is better. Validity, "
            "uniqueness and atom / molecule stability follow Table 6 of the reference.",
        ),
    )


def distribution_table(runs, baselines=None):
    tested = [run for run in runs if run["test"]]
    rows = [
        (run["name"], *_metrics(run["test"]["samples"], DISTRIBUTION)) for run in tested
    ]
    if baselines and baselines["reference"] == "test":
        rows += [
            (b["name"], *_metrics(b, DISTRIBUTION))
            for b in baselines["baselines"].values()
        ]
    if not rows:
        return None
    return Table(
        "test_distribution",
        f"Distribution match and relaxed sample quality, {_sample_sizes(tested, baselines)} samples per "
        "generator.",
        ("Generator", *(label for _, label in DISTRIBUTION)),
        rows,
        (
            "VUN: valid, connected, unique and novel. The relaxed variants allow a +1 formal charge on N, S and "
            "O and keep the largest fragment, as the reference implementation does. TV: total variation distance "
            "to the test molecules (0 = identical).",
        ),
    )


BENCHMARK_METRICS = (
    ("snn", "SNN", 3),
    ("frag", "Frag", 3),
    ("scaf", "Scaf", 3),
    ("fcd", "FCD", 2),
    ("filters", "Filters", 3),
)


def benchmark_table(runs):
    """The MOSES distribution metrics, computed only where the dataset has them."""
    tested = [run for run in runs if run["test"] and run["test"].get("distribution")]
    if not tested:
        return None
    rows = [(run["name"], *(_fmt(run["test"]["distribution"].get(key), digits)
                            for key, _, digits in BENCHMARK_METRICS))
            for run in tested]
    return Table(
        "moses_metrics",
        f"Distribution metrics of the MOSES benchmark, {_sample_sizes(tested, None)} samples per generator.",
        ("Generator", *(label for _, label, _ in BENCHMARK_METRICS)),
        rows,
        (
            "SNN: mean Tanimoto similarity of a generated molecule to its nearest test molecule; Frag and Scaf: "
            "cosine similarity of the BRICS fragment and the Murcko scaffold frequencies against the test set; "
            "FCD: Frechet ChemNet distance, lower is better; Filters: share of molecules passing the MOSES "
            "filters. All but FCD are higher is better. FCD and Filters need fcd_torch and molsets and are "
            "left empty where those are missing.",
        ),
    )


BASELINE_METRICS = (
    ("validity", "Valid"),
    ("atm_stable", "Atom\nstable"),
    ("mol_stable", "Mol\nstable"),
    ("vun", "VUN"),
    ("novelty", "Novel"),
    ("tv_atom_types", "TV\natoms"),
    ("tv_valence", "TV\nvalence"),
)


def baseline_table(runs, baselines=None):
    if not (baselines and baselines["reference"] == "test"):
        return None
    rows = [
        (run["name"], *_metrics(run["test"]["samples"], BASELINE_METRICS))
        for run in runs
        if run["test"]
    ]
    rows += [
        (b["name"], *_metrics(b, BASELINE_METRICS))
        for b in baselines["baselines"].values()
    ]
    if not rows:
        return None
    return Table(
        "baselines",
        "The trained models against the two non-learned baselines.",
        ("Generator", *(label for _, label in BASELINE_METRICS)),
        rows,
        (
            "Against the two non-learned baselines, the valence heuristic achieves perfect validity by "
            "construction, while the untrained prior matches marginal histograms via independent sampling. "
            "Only molecule stability and valence distance rank the generators as expected.",
        ),
    )


SWEEP_METRICS = (
    ("test_nll", "Test\nNLL", "$\\Delta$ NLL", 2),
    ("validity", "Valid", "$\\Delta$ Valid", 3),
    ("atm_stable", "Atom\nstable", "$\\Delta$ Atom", 3),
    ("mol_stable", "Mol\nstable", "$\\Delta$ Mol", 3),
)


def metric(run, key):
    """A run's test metric, wherever it lives: the sample summary or the top level of test_results.json."""
    test = run["test"]
    return test["samples"].get(key) if key in test["samples"] else test.get(key)


def _short_labels(names):
    prefix = names[0]
    for name in names[1:]:
        while not name.startswith(prefix):
            prefix = prefix[:-1]
    prefix = prefix[: prefix.rfind("_") + 1]
    return {name: name[len(prefix) :] or name for name in names}


def _cost(run):
    rows = [r for r in run["metrics"] if "elapsed_min" in r]
    epochs = rows[-1].get(_xkey(rows)) if rows else None
    per_epoch = rows[-1]["elapsed_min"] / epochs if epochs else None
    memory = max((r["gpu_mem_gb"] for r in run["metrics"] if "gpu_mem_gb" in r), default=None)
    return per_epoch, memory


def sweep_table(runs, base):
    tested = [run for run in runs if run["test"]]
    if base not in tested:
        return None
    labels = _short_labels([run["name"] for run in tested])

    def row(run):
        per_epoch, memory = _cost(run)
        cells = [
            labels[run["name"]] + (" (base)" if run is base else ""),
            _fmt(run["test"].get("epoch"), 0),
            _fmt(per_epoch, 2),
            _fmt(memory, 1),
        ]
        for key, _, _, digits in SWEEP_METRICS:
            value, reference = metric(run, key), metric(base, key)
            delta = (
                "-"
                if run is base or value is None or reference is None
                else f"{value - reference:+.{digits}f}"
            )
            cells += [_fmt(value, digits), delta]
        return tuple(cells)

    def effect(run):
        value, reference = metric(run, "test_nll"), metric(base, "test_nll")
        return (
            -abs(value - reference)
            if value is not None and reference is not None
            else 0.0
        )

    rows = [row(base)] + [
        row(run) for run in sorted((r for r in tested if r is not base), key=effect)
    ]
    header = ("Run", "Epochs", "min/ep.", "GPU\n(GB)")
    for _, value_label, delta_label, _digits in SWEEP_METRICS:
        header += (value_label, delta_label)
    return Table(
        "sweep_summary",
        "One-factor-at-a-time sweep against the reference configuration.",
        header,
        rows,
        (
            "Each run changes a single parameter of the base; all others are at their defaults. Rows are "
            "ordered by the absolute change in test NLL. Runs stop on a wall-time budget, so the epochs reached "
            "differ and are reported alongside, together with the minutes each epoch took and the peak GPU "
            "memory the run allocated.",
        ),
    )


def _delta(run, base, key):
    value, reference = metric(run, key), metric(base, key)
    return None if value is None or reference is None else value - reference


def noise_floor(runs):
    def signature(run):
        config = run["config"]
        return (
            json.dumps(config["model"]["params"], sort_keys=True),
            config.get("transition"),
            config.get("diffusion_steps"),
            config.get("batch_size"),
            config.get("lr"),
            config.get("weight_decay"),
            config.get("edge_loss_weight"),
        )

    groups = {}
    for run in runs:
        if run["test"]:
            groups.setdefault(signature(run), []).append(run)
    repeats = next((group for group in groups.values() if len(group) > 1), None)
    if repeats is None:
        return None, ()
    a, b = repeats[:2]
    floor = {
        key: abs(_delta(a, b, key))
        for key, _, _, _ in SWEEP_METRICS
        if _delta(a, b, key) is not None
    }
    return floor, (a["name"], b["name"])


def effect_sizes(runs, base, floor=None):
    others = [run for run in runs if run["test"] and run is not base]
    if not others:
        return None
    if floor is None:
        floor, _ = noise_floor(runs)
    floor = floor or {}
    order = sorted(others, key=lambda run: -abs(_delta(run, base, "test_nll") or 0.0))
    labels = _short_labels([run["name"] for run in order])
    fig, axes = figure(FULL_WIDTH, 0.24 * len(order) + 1.2, 1, len(SWEEP_METRICS), sharey=True)
    for ax, (key, label, _, _) in zip(axes, SWEEP_METRICS):
        band = floor.get(key)
        if band:
            ax.axvspan(-band, band, color=MUTED, alpha=0.45, lw=0)
        ax.axvline(0, color=INK_2, lw=0.8)
        values = [_delta(run, base, key) for run in order]
        magnitudes = sorted((abs(v) for v in values if v is not None), reverse=True)
        limit = 1.3 * magnitudes[1] if len(magnitudes) > 1 and magnitudes[0] > 4 * magnitudes[1] else None
        for y, value in enumerate(values):
            if value is None:
                continue
            inside = band is not None and abs(value) <= band
            color = MUTED if inside else SERIES[0]
            if limit is not None and abs(value) > limit:
                edge = limit if value > 0 else -limit
                ax.plot(edge, y, marker=">" if value > 0 else "<", ms=5, color=color, zorder=3, clip_on=False)
                ax.annotate(f"{value:+.0f}", (edge, y), textcoords="offset points",
                            xytext=(6 if value < 0 else -6, 0), ha="left" if value < 0 else "right",
                            va="center", fontsize=5.5, color=color)
            else:
                ax.plot(value, y, marker="o", ms=4, color=color, zorder=3)
        if limit is not None:
            ax.set_xlim(-limit * 1.1, limit * 1.1)
        ax.set_title(label)
        ax.set_xlabel(f"$\\Delta$ vs. base")
        ax.grid(True, axis="x")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([labels[run["name"]] for run in order], fontsize=6)
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig


def _bulk_range(series):
    pooled = [v for values in series for v in values]
    finals = sorted(values[-1] for values in series if values)
    if not pooled or not finals:
        return None, set()
    mid = finals[len(finals) // 2]
    deviations = sorted(abs(v - mid) for v in finals)
    mad = deviations[len(deviations) // 2]
    outliers = {i for i, values in enumerate(series) if values and mad and abs(values[-1] - mid) > 12 * mad}
    inside = [v for i, values in enumerate(series) if i not in outliers for v in values]
    if not inside:
        return None, set()
    bulk = max(inside) - min(inside)
    if bulk <= 0 or max(pooled) - min(pooled) < 2 * bulk:
        return None, set()
    pad = 0.06 * bulk
    return (min(inside) - pad, max(inside) + pad), outliers


CONFIG_IGNORED = {
    "git", "host", "python", "rdkit", "torch", "torch_geometric", "slurm_job_id", "run_name", "device",
    "parameters", "resumed_from_epoch", "max_minutes", "epochs", "seed", "train_bonds_per_mol",
    "train_molecules", "val_molecules", "test_molecules",
}


def _flat(config, prefix=""):
    flat = {}
    for key, value in config.items():
        if not prefix and key in CONFIG_IGNORED:
            continue
        if isinstance(value, dict):
            flat.update(_flat(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def varied(run, base):
    """The configuration entries in which a run differs from the base, as (dotted key, value) pairs."""
    reference, config = _flat(base["config"]), _flat(run["config"])
    return [(key, config.get(key)) for key in sorted(set(reference) | set(config))
            if reference.get(key) != config.get(key)]


def group_of(run, base):
    """Name of the sweep group a run belongs to: the configuration entry it changes against the base."""
    return _group(varied(run, base))


def _group(changes):
    keys = [key for key, _ in changes]
    if not keys:
        return "repeated base"
    if "transition" in keys:
        return "transition"
    if all(key.endswith(".features.node_index") for key in keys):
        return "node_index"
    if all(".features." in key for key in keys):
        return "features"
    leaves = sorted({key.split(".")[-1] for key in keys})
    return "hidden dim" if leaves == ["dim_ffX", "dx"] else " / ".join(leaves)


def _variant_label(name, changes, panel_leaves):
    if not changes:
        return name
    values = {str(value) for _, value in changes}
    value = values.pop() if len(values) == 1 else ", ".join(sorted(values))
    if len(panel_leaves) <= 1:
        return value
    return f"{'+'.join(sorted({key.split('.')[-1] for key, _ in changes}))}={value}"


def _elapsed(run):
    rows = [r for r in run["metrics"] if "elapsed_min" in r]
    return {r[_xkey(rows)]: r["elapsed_min"] for r in rows} if rows else None


def _minutes(lookup, epochs):
    keys = sorted(lookup)
    out = []
    for e in epochs:
        if e in lookup:
            out.append(lookup[e])
            continue
        below = [k for k in keys if k < e] or [keys[0]]
        above = [k for k in keys if k > e] or [keys[-1]]
        a, b = below[-1], above[0]
        out.append(lookup[a] if a == b else lookup[a] + (lookup[b] - lookup[a]) * (e - a) / (b - a))
    return out


def learning_curves(runs, base, key="val_nll", title="Validation NLL per molecule"):
    """One panel per swept parameter: the base against the runs that change exactly that parameter. The training
    losses themselves are not comparable across the sweep (the edge weight and the transition matrix change the
    objective), so the panels show the validation bound over wall-clock time.
    """
    groups = {}
    for run in runs:
        if run is base:
            continue
        changes = varied(run, base)
        groups.setdefault(_group(changes), []).append((run, changes))
    if not groups:
        return None
    labels = _short_labels([run["name"] for run in runs])
    lookups = {id(run): _elapsed(run) for run in runs}
    on_time = all(lookups.values())

    def curve(run):
        x, y = _col(run["metrics"], key)
        return (_minutes(lookups[id(run)], x) if on_time and x else x), y

    base_x, base_y = curve(base)
    order = sorted(groups, key=lambda name: (name == "repeated base", name))
    limits, _ = _bulk_range([curve(run)[1] for run in runs])
    columns = min(4, len(order))
    rows = -(-len(order) // columns)
    fig, axes = figure(FULL_WIDTH, 1.55 * rows + 0.5, rows, columns, sharex=True, squeeze=False)
    for ax, name in zip(axes.flat, order):
        members = groups[name]
        leaves = {key_.split(".")[-1] for _, changes in members for key_, _ in changes}
        ax.plot(base_x, base_y, color=MUTED, lw=1.2, zorder=1)
        inside = [base_y]
        for (run, changes), color in zip(members, SERIES):
            x, y = curve(run)
            if not x:
                continue
            ax.plot(x, y, color=color, lw=1.2, marker="o", ms=2, zorder=3,
                    label=_variant_label(labels[run["name"]], changes, leaves))
            inside.append(y)
        own = limits and any(v < limits[0] or v > limits[1] for y in inside for v in y)
        ax.set_ylim(*(limits if limits and not own else ax.get_ylim()))
        ax.set_title(f"{name} (own scale)" if own else name)
        ax.grid(True, axis="y")
        ax.legend(fontsize=5.5, loc="upper right")
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    label = "training time (min)" if on_time else _xlabel(runs, "metrics")
    for index, ax in enumerate(axes.flat[:len(order)]):
        if index + columns >= len(order):
            ax.set_xlabel(label)
            ax.tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel(title, fontsize=6)
    fig.tight_layout()
    fig.legend(handles=[Line2D([], [], color=MUTED, lw=1.2, label=f"base ({base['name']})")],
               loc="upper center", bbox_to_anchor=(0.5, 0.0))
    return fig


def validity_vs_stability(runs, baselines=None):
    points = [
        (run["test"]["samples"].get("validity"), run["test"]["samples"].get("mol_stable"))
        for run in runs
        if run["test"]
    ]
    points = [(x, y) for x, y in points if x is not None and y is not None]
    if not points:
        return None
    fig, ax = figure(HALF_WIDTH * 1.6, 2.6)
    ax.plot(
        [x for x, _ in points],
        [y for _, y in points],
        ls="none",
        marker="o",
        ms=4,
        color=SERIES[0],
        zorder=3,
        label=f"trained models ({len(points)})",
    )
    if baselines and baselines["reference"] == "test":
        for entry, color, marker in zip(baselines["baselines"].values(), SERIES[1:], ("s", "^")):
            x, y = entry.get("validity"), entry.get("mol_stable")
            if x is None or y is None:
                continue
            ax.plot(x, y, ls="none", marker=marker, ms=7, color=color, zorder=4, label=entry["name"])
    ax.set(
        xlabel="Validity",
        ylabel="Molecule stability",
        xlim=(-0.05, 1.05),
        ylim=(-0.05, 0.9),
    )
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    return fig


COST_PANELS = (("validity", "Validity"), ("mol_stable", "Molecule stability"))
COST_SPREAD = 1.25  # a sweep group counts as cost-varying when its slowest run takes this much longer than its fastest


def _variant_value(changes):
    return ", ".join(sorted({str(value) for _, value in changes}))


def quality_vs_cost(runs, base):
    """What a minute of training buys. Only a few parameters change the cost at all; those are drawn as a curve
    through their values, the rest sit in an unlabelled cluster at the cost of the base."""
    tested = [run for run in runs if run["test"] and _cost(run)[0] is not None]
    if base not in tested:
        return None
    cost = {id(run): _cost(run)[0] for run in tested}
    families = {}
    for run in tested:
        if run is not base:
            families.setdefault(group_of(run, base), []).append(run)
    varying, flat = {}, []
    for name, members in sorted(families.items()):
        costs = [cost[id(run)] for run in members] + [cost[id(base)]]
        if min(costs) > 0 and max(costs) / min(costs) > COST_SPREAD:
            varying[name] = sorted(members + [base], key=lambda run: cost[id(run)])
        else:
            flat += members
    panels = [(key, title) for key, title in COST_PANELS
              if any(run["test"]["samples"].get(key) is not None for run in tested)]
    if not panels:
        return None
    width = FULL_WIDTH if len(panels) > 1 else HALF_WIDTH * 1.7
    fig, axes = figure(width, 2.8, 1, len(panels), squeeze=False)
    for ax, (key, title) in zip(axes.flat, panels):
        value = {id(run): run["test"]["samples"].get(key) for run in tested}
        if value[id(base)] is not None:
            ax.axhline(value[id(base)], color=MUTED, lw=0.7, ls="--", zorder=1)
        ax.axvline(cost[id(base)], color=MUTED, lw=0.7, ls="--", zorder=1)
        for run in flat:
            if value[id(run)] is not None:
                ax.plot(cost[id(run)], value[id(run)], ls="none", marker="o", ms=3, color=MUTED, zorder=2)
        for family, ((name, members), color) in enumerate(zip(varying.items(), RUN_COLORS[1:])):
            points = [(cost[id(run)], value[id(run)]) for run in members if value[id(run)] is not None]
            if len(points) < 2:
                continue
            ax.plot([x for x, _ in points], [y for _, y in points], color=color, lw=1.1, marker="o", ms=3.5,
                    zorder=3, label=name)
            for run in members:
                if run is not base and value[id(run)] is not None:
                    below = family % 2 == 0
                    ax.annotate(_variant_value(varied(run, base)), (cost[id(run)], value[id(run)]),
                                textcoords="offset points", xytext=(0, -9 if below else 7), ha="center",
                                va="top" if below else "bottom", fontsize=5.5, color=color)
        if value[id(base)] is not None:
            ax.plot(cost[id(base)], value[id(base)], ls="none", marker="o", ms=7, color=SERIES[0], zorder=5)
            ax.annotate("base", (cost[id(base)], value[id(base)]), textcoords="offset points", xytext=(8, 1),
                        fontsize=6, color=SERIES[0], zorder=5)
        ax.set(title=title, xlabel="minutes per epoch", ylabel=title)
        ax.grid(True)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if flat:
        handles.append(Line2D([], [], color=MUTED, ls="none", marker="o", ms=3,
                              label=f"{len(flat)} runs at the cost of the base"))
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), 4))
    return fig


DENOISING_PARTS = (("atoms", "Atom types"), ("bonds", "Bond types"))


def _denoising_bins(run):
    """The denoising buckets of a run on a t/T axis: the levels are a fixed fraction of each run's own T, so runs
    with a different number of diffusion steps line up."""
    bins = run["test"].get("denoising") if run["test"] else None
    if not bins:
        return None
    steps = max(int(key.split("-")[1]) for key in bins)
    return [sum(int(v) for v in key[1:].split("-")) / 2 / steps for key in bins], list(bins.values())


def _deviating(curves):
    """Indices of the curves that leave the pack, against the pointwise median and the typical spread."""
    if len(curves) < 3:
        return set()
    middle = [sorted(curve[i] for curve in curves)[len(curves) // 2] for i in range(len(curves[0]))]
    gaps = [max(abs(v - m) for v, m in zip(curve, middle)) for curve in curves]
    limit = max(6 * sorted(gaps)[len(gaps) // 2], 0.03)
    return {i for i, gap in enumerate(gaps) if gap > limit}


def denoising_floor(runs, base=None):
    """Denoising quality against the two levels it can never fall below: always predicting the majority class, and
    chance over the classes. Accuracy flatters the model at high noise, the balanced variant does not."""
    tested = [run for run in runs if run["test"] and run["test"].get("denoising")]
    if not tested:
        return None
    labels = _short_labels([run["name"] for run in tested])
    data = [_denoising_bins(run) for run in tested]
    deviating = set()
    for part, _ in DENOISING_PARTS:
        deviating |= _deviating([[b[part]["balanced_accuracy"] for b in bins] for _, bins in data])
    deviating -= {tested.index(base)} if base in tested else set()
    palette = dict(zip(sorted(deviating), SERIES[1:] + CLASS_COLORS[3:]))
    fig, axes = figure(FULL_WIDTH, 2.7, 1, len(DENOISING_PARTS), sharey=True)
    for ax, (part, title) in zip(axes, DENOISING_PARTS):
        support = data[0][1][0][part]["support"]
        majority, chance = max(support) / sum(support), 1 / len(support)
        for level, note, below in ((majority, "majority class only", True), (chance, "chance", False)):
            ax.axhline(level, color=INK_2, lw=0.8, ls=":", zorder=2)
            ax.annotate(note, (0.015, level), xycoords=("axes fraction", "data"), textcoords="offset points",
                        xytext=(0, -4 if below else 3), va="top" if below else "bottom",
                        fontsize=5.5, color=INK_2)
        for index, (run, (x, bins)) in enumerate(zip(tested, data)):
            is_base = run is base
            color = SERIES[0] if is_base else palette.get(index, MUTED)
            width = 1.5 if is_base or index in palette else 0.9
            order = 5 if is_base else (4 if index in palette else 1)
            for metric, style in (("accuracy", "-"), ("balanced_accuracy", "--")):
                ax.plot(x, [b[part][metric] for b in bins], color=color, lw=width, ls=style, zorder=order)
        ax.set(title=title, xlabel="noise level $t/T$", xlim=(0, 1), ylim=(0, 1.05))
        ax.grid(True, axis="y")
    axes[0].set_ylabel("accuracy (solid) / balanced (dashed)")
    handles = [Line2D([], [], color=SERIES[0], lw=1.5, label=f"{labels[base['name']]} (base)")] if base in tested else []
    handles += [Line2D([], [], color=palette[i], lw=1.5, label=labels[tested[i]["name"]]) for i in sorted(palette)]
    handles.append(Line2D([], [], color=MUTED, lw=0.9, label=f"other runs ({len(tested) - len(palette) - (base in tested)})"))
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), 4))
    return fig


OVERVIEW = (
    ("validity", "Valid"),
    ("valid_connected", "V+C"),
    ("uniqueness", "Unique"),
    ("novelty", "Novel"),
    ("vun", "VUN"),
    ("atm_stable", "Atom\nstable"),
    ("mol_stable", "Mol\nstable"),
    ("tv_valence", "TV\nvalence"),
)


def dataset_label(run):
    """The dataset of a run, without the flag that only says how bonds are encoded, plus the subset if it is one."""
    subset = run["config"].get("subset_size")
    return run["info"].key.removesuffix("_arom") + (f" ({subset // 1000}k)" if subset else "")


def overview_table(runs, baselines_of):
    """Milestones and datasets side by side: every generator against the two non-learned baselines of its own
    dataset. Rows are grouped by dataset because the baselines, the atom list and the graph sizes differ."""
    groups = {}
    for run in runs:
        if run["test"]:
            groups.setdefault(dataset_label(run), []).append(run)
    if not groups:
        return None
    rows = []
    for label, members in groups.items():
        baselines = next((b for b in map(baselines_of, members) if b), None)
        if baselines:
            for entry in baselines["baselines"].values():
                rows.append((label, entry["name"], *(_fmt(entry.get(key)) for key, _ in OVERVIEW)))
        for run in members:
            rows.append((label, run["name"], *(_fmt(metric(run, key)) for key, _ in OVERVIEW)))
    return Table(
        "overview",
        "Overview without ablations over all model types with a selection of metrics.",
        ("Dataset", "Generator", *(label for _, label in OVERVIEW)),
        rows,
        align="ll" + "r" * len(OVERVIEW),
    )
