"""Figures that put the datasets side by side. The per-dataset sweeps answer what a single parameter does; these
answer whether the sweep says the same thing on both datasets, and what the sample metrics actually track.
"""

import math

from digress.report.runs import metric
from digress.report.style import CLASS_COLORS, FULL_WIDTH, INK_2, MUTED, RUN_COLORS, SERIES, figure

CONTRIBUTION_COLORS = CLASS_COLORS

FIT_PANELS = (("validity", "Valid"), ("novelty", "Novel"), ("vun", "VUN"))


def display_label(key):
    """The dataset key without the flag that only says how bonds are encoded."""
    return key.removesuffix("_arom")


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if not sx or not sy:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def _fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    spread = sum((x - mx) ** 2 for x in xs)
    if not spread:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / spread
    return slope, my - slope * mx


def _segment(line, low, high, floor=0.0, ceiling=1.0):
    """The fitted line cut back to where it still means something: a share cannot leave [0, 1]."""
    slope, intercept = line
    ends = []
    for x in (low, high):
        y = slope * x + intercept
        if slope and y > ceiling:
            x, y = (ceiling - intercept) / slope, ceiling
        elif slope and y < floor:
            x, y = (floor - intercept) / slope, floor
        ends.append((x, y))
    return ends


def fit_vs_quality(datasets):
    """How the likelihood bound relates to the sample metrics, one row per dataset. All panels share the vertical
    scale: a metric that barely moves across the sweep is then visibly flat rather than stretched to fill its own
    axis, which is what separates a saturated metric from an informative one.
    """
    rows = [(label, [run for run in runs if run["test"]], base) for label, runs, base in datasets]
    rows = [row for row in rows if len(row[1]) >= 3]
    if not rows:
        return None
    fig, axes = figure(FULL_WIDTH, 2.1 * len(rows) + 0.5, len(rows), len(FIT_PANELS),
                       sharex="row", sharey=True, squeeze=False)
    for (label, runs, base), row in zip(rows, axes):
        nll = [metric(run, "test_nll") for run in runs]
        for ax, (key, title) in zip(row, FIT_PANELS):
            values = [metric(run, key) for run in runs]
            points = [(x, y) for x, y in zip(nll, values) if x is not None and y is not None]
            if len(points) < 3:
                ax.set_visible(False)
                continue
            xs, ys = [x for x, _ in points], [y for _, y in points]
            line = _fit(xs, ys)
            if line:
                ends = _segment(line, min(xs), max(xs))
                ax.plot([x for x, _ in ends], [y for _, y in ends], color=SERIES[1], lw=1.0, zorder=2)
            ax.plot(xs, ys, ls="none", marker="o", ms=3.5, color=INK_2, zorder=3)
            if base in runs:
                ax.plot(metric(base, "test_nll"), metric(base, key), ls="none", marker="o", ms=6,
                        color=SERIES[0], zorder=4)
            r = pearson(xs, ys)
            ax.annotate(f"$r = {r:+.2f}$   span {max(ys) - min(ys):.2f}" if r is not None else "",
                        (0.5, 0.03), xycoords="axes fraction", ha="center", fontsize=6, color=INK_2)
            ax.set_title(f"{display_label(label)}: {title}")
            ax.grid(True)
        row[0].set_ylabel("share of samples")
        row[len(row) // 2].set_xlabel("test NLL per molecule")
    axes[0][0].set_ylim(0, 1.05)
    fig.tight_layout()
    return fig


NLL_TERMS = (
    ("test_E_kl_nll", "edges (KL)", 1),
    ("test_X_kl_nll", "nodes (KL)", 1),
    ("test_log_pN_nll", "graph size", -1),
    ("test_X_logp_nll", "nodes ($L_0$)", -1),
    ("test_E_logp_nll", "edges ($L_0$)", -1),
    ("test_kl_prior_nll", "prior", 1),
)


def mean_graph_size(run):
    """Atoms per molecule, from the cached dataset where it is at hand and otherwise from the run's own samples
    (which track the reference closely: the size TV distance stays below 0.04)."""
    from digress.data.dataset import cache_path
    from digress.report.runs import generated_smiles

    path = cache_path(run["info"].key.removesuffix("_arom"), run["config"].get("subset_size"))
    if path.exists():
        import torch
        masks = torch.load(path, weights_only=False)["masks"].bool()
        return float(masks.sum(1).float().mean()), "dataset"
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    sizes = [mol.GetNumAtoms() for mol in
             (Chem.MolFromSmiles(s, sanitize=False) for s in generated_smiles(run) or [] if s) if mol]
    return (sum(sizes) / len(sizes), "samples") if sizes else (None, None)


def nll_composition(datasets):
    """Where the variational bound sits. The totals are dominated by the edges simply because a graph has far more
    node pairs than nodes, so the second panel divides each part by the entries it is summed over: the node terms by
    the atoms of a molecule, the edge terms by its ordered pairs, which is how the bound counts them.
    """
    entries = [(label, base) for label, _, base in datasets if base["test"]]
    if not entries:
        return None
    sizes = {label: mean_graph_size(base) for label, base in entries}
    entries.sort(key=lambda e: sizes[e[0]][0] or 0.0)  # smallest molecules first, so the tall bars sit right
    contributions = {key: [sign * base["test"].get(key, 0.0) for _, base in entries]
                     for key, _, sign in NLL_TERMS}
    totals = [sum(contributions[key][i] for key in contributions) for i in range(len(entries))]
    named = [(key, name) for key, name, _ in NLL_TERMS
             if any(abs(v) >= 0.01 * t for v, t in zip(contributions[key], totals))]
    rest = [sum(contributions[key][i] for key, _, _ in NLL_TERMS if (key, _) not in named
                and key not in {k for k, _ in named}) for i in range(len(entries))]
    fig, axes = figure(FULL_WIDTH, 2.8, 1, 2)
    positions = range(len(entries))
    bottom = [0.0] * len(entries)
    for (key, name), color in zip(named, CONTRIBUTION_COLORS):
        values = contributions[key]
        axes[0].bar(positions, values, 0.55, bottom=bottom, color=color, label=name)
        bottom = [b + v for b, v in zip(bottom, values)]
    if any(abs(v) > 0 for v in rest):
        axes[0].bar(positions, rest, 0.55, bottom=bottom, color=MUTED, label="other")
        bottom = [b + v for b, v in zip(bottom, rest)]
    for x, total in zip(positions, bottom):
        axes[0].annotate(f"{total:.0f}", (x, total), textcoords="offset points", xytext=(0, 3),
                         ha="center", fontsize=6, color=INK_2)
    axes[0].set(title="Variational bound per molecule", ylabel="contribution")
    axes[0].legend(fontsize=6, loc="upper left")

    per_node = [base["test"]["test_X_kl_nll"] / sizes[label][0] if sizes[label][0] else None
                for label, base in entries]
    per_pair = [base["test"]["test_E_kl_nll"] / (sizes[label][0] * (sizes[label][0] - 1)) if sizes[label][0] else None
                for label, base in entries]
    for offset, values, name, color in ((-0.2, per_node, "per atom", SERIES[0]),
                                        (0.2, per_pair, "per ordered pair", SERIES[1])):
        axes[1].bar([p + offset for p in positions], [v or 0.0 for v in values], 0.4, color=color, label=name)
        for x, v in zip(positions, values):
            if v is not None:
                axes[1].annotate(f"{v:.2f}", (x + offset, v), textcoords="offset points", xytext=(0, 3),
                                 ha="center", fontsize=6, color=INK_2)
    axes[1].set(title="The same KL terms, per graph entry", ylabel="contribution")
    axes[1].legend(fontsize=6)
    for ax in axes:
        ax.set_xticks(list(positions))
        ax.set_xticklabels([f"{display_label(label)}\n{sizes[label][0]:.1f} atoms" if sizes[label][0]
                            else display_label(label) for label, _ in entries])
        ax.grid(True, axis="y")
    fig.tight_layout()
    return fig


def denoising_across_datasets(datasets):
    """Whether the denoiser gives out at the same relative noise level on every dataset. Each dataset brings its own
    set of classes, so each gets its own chance level of one over the number of classes.
    """
    from digress.report.runs import _denoising_bins, DENOISING_PARTS

    entries = [(label, base) for label, _, base in datasets
               if base["test"] and base["test"].get("denoising")]
    if not entries:
        return None
    fig, axes = figure(FULL_WIDTH, 2.7, 1, len(DENOISING_PARTS), sharey=True)
    for ax, (part, title) in zip(axes, DENOISING_PARTS):
        for (label, base), color in zip(entries, RUN_COLORS):
            x, bins = _denoising_bins(base)
            ax.plot(x, [b[part]["balanced_accuracy"] for b in bins], color=color, lw=1.4, marker="o", ms=3,
                    zorder=3, label=display_label(label))
            support = bins[0][part]["support"]
            ax.axhline(1 / len(support), color=color, lw=0.7, ls=":", zorder=1)
        ax.set(title=f"{title}: balanced accuracy", xlabel="noise level $t/T$", xlim=(0, 1), ylim=(0, 1.05))
        ax.grid(True, axis="y")
    axes[0].set_ylabel("balanced accuracy")
    axes[0].annotate("dotted: chance level, one per dataset", (0.03, 0.04), xycoords="axes fraction",
                     fontsize=5.5, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), 4))
    return fig
