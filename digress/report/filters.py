"""Milestone 1 against Milestone 2 preprocessing: which molecules each pipeline keeps and how that changes the
element composition. The Milestone 1 side is recomputed from the PyTorch Geometric SMILES with the old filter
(unparsable / too many atoms / unsupported element / formal charge), the Milestone 2 side is read from the cache.
"""

from collections import Counter

import torch
from rdkit import Chem, RDLogger

from digress.data.dataset import cache_path, load_qm9, molecule_to_record
from digress.data.info import QM9
from digress.report.style import FULL_WIDTH, SERIES, figure
from digress.report.tables import Table

MS1_ORDER = ("unparsable", "too_many_atoms", "unsupported_element", "charged")
MS1_LABELS = {
    "unparsable": "not parsable by RDKit",
    "too_many_atoms": "more than 9 heavy atoms",
    "unsupported_element": "element outside C, N, O, F",
    "charged": "non-zero formal charge",
}


def _composition(per_molecule):
    atoms, has = Counter(), Counter()
    for types in per_molecule:
        atoms.update(types)
        has.update(set(types))
    return atoms, has


def milestone2_composition(subset_size=None):
    cache = torch.load(cache_path("qm9", subset_size), weights_only=False)
    masks = cache["masks"].bool()
    return len(cache["atoms"]), _composition(a[m].tolist() for a, m in zip(cache["atoms"], masks))


def milestone1_composition():
    RDLogger.DisableLog("rdApp.*")
    smiles, _ = load_qm9()
    skipped, kept = Counter(), []
    for entry in smiles:
        mol = Chem.MolFromSmiles(entry)
        record, reason = molecule_to_record(mol, QM9)
        if record is None:
            skipped[reason] += 1
            continue
        kept.append([QM9.atom_list.index(atom.GetSymbol()) for atom in mol.GetAtoms()])
    return len(smiles), len(kept), skipped, _composition(kept)


def filter_table(total, kept, skipped):
    rows = [("all molecules", "--", f"{total:,}", "--", f"{total:,}")]
    remaining = total
    for reason in MS1_ORDER:
        removed = skipped.get(reason, 0)
        remaining -= removed
        rows.append((MS1_LABELS[reason], f"{removed:,}", f"{remaining:,}", "0", f"{total:,}"))
    return Table(
        "preprocessing_filters",
        "Molecules removed by each filter step of the Milestone 1 pipeline, against the current one.",
        ("Filter step", "M1 removed", "M1 left", "M2 removed", "M2 left"),
        rows,
        (
            "Both pipelines start from the same molecules of QM9. Milestone 1 parsed the SMILES derived by PyTorch "
            "Geometric and discarded everything it could not represent; the current pipeline reads the bonds from "
            "the SDF file directly, which removes the cause of the formal charges and makes the chemical filters "
            "unnecessary. Graphs that RDKit refuses to sanitize are retained and only recorded.",
        ),
    )


def composition_table(ms1, ms2, n_ms1, n_ms2):
    (atoms1, has1), (atoms2, has2) = ms1, ms2
    total1, total2 = sum(atoms1.values()), sum(atoms2.values())
    rows = [
        (
            element,
            f"{100 * atoms1[k] / total1:.1f}",
            f"{100 * atoms2[k] / total2:.1f}",
            f"{100 * has1[k] / n_ms1:.1f}",
            f"{100 * has2[k] / n_ms2:.1f}",
        )
        for k, element in enumerate(QM9.atom_list)
    ]
    return Table(
        "preprocessing_composition",
        "Element composition of the molecules each pipeline keeps (%).",
        ("Element", "M1 atoms", "M2 atoms", "M1 molecules", "M2 molecules"),
        rows,
        (
            "``atoms'' is the share among all heavy atoms, ``molecules'' the share of molecules containing the "
            "element at least once. Almost all molecules that Milestone 1 discarded for a formal charge contain "
            "nitrogen, so dropping that filter restores the nitrogen content of the dataset.",
        ),
    )


def composition_figure(ms1, ms2, n_ms1, n_ms2):
    (atoms1, has1), (atoms2, has2) = ms1, ms2
    total1, total2 = sum(atoms1.values()), sum(atoms2.values())
    panels = (
        ("Share of heavy atoms", [100 * atoms1[k] / total1 for k in range(len(QM9.atom_list))],
         [100 * atoms2[k] / total2 for k in range(len(QM9.atom_list))]),
        ("Molecules containing the element", [100 * has1[k] / n_ms1 for k in range(len(QM9.atom_list))],
         [100 * has2[k] / n_ms2 for k in range(len(QM9.atom_list))]),
    )
    fig, axes = figure(FULL_WIDTH, 2.4, 1, 2)
    positions = range(len(QM9.atom_list))
    for ax, (title, first, second) in zip(axes, panels):
        ax.bar([p - 0.2 for p in positions], first, width=0.4, color=SERIES[0], label="Milestone 1 filter")
        ax.bar([p + 0.2 for p in positions], second, width=0.4, color=SERIES[1], label="current pipeline")
        ax.set_xticks(list(positions))
        ax.set_xticklabels(QM9.atom_list)
        ax.set(title=title, ylabel="%")
        ax.grid(True, axis="y")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    return fig
