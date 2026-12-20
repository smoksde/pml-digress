import random
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

from digress.config import (
    CACHE_DIR,
    DATA_DIR,
    DATA_WORKERS,
    QM9_TARGETS,
    QM9_TEST_FRACTION,
    QM9_TRAIN_SIZE,
    RANDOM_SEED,
)
from digress.data.chem import build_mol_with_partial_charges, edge_position, flat_smiles, mol_to_arrays
from digress.data.graphs import edge_vector_to_adj
from digress.data.info import QM9, get_info, resolve_aromatic

CACHE_VERSION = 7   # local ver. 4, from 81/9/10 to 80/10/10 split -> ver. 5 (current) -> ver. 6 fix: correct splits for moses dataset
# ver. 7 --> no longer drop dupes, remove after splitting as in reference implementation
SKIP_REASONS = (
    "unparsable",
    "too_many_atoms",
    "unsupported_element",
    "charged",
    "conversion_failed",
)


def molecule_to_record(mol, info=QM9):
    if mol is None:
        return None, "unparsable"
    if mol.GetNumAtoms() > info.max_atoms:
        return None, "too_many_atoms"
    if any(a.GetSymbol() not in info.atom_list for a in mol.GetAtoms()):
        return None, "unsupported_element"
    if any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
        return None, "charged"
    try:
        return mol_to_arrays(mol, info), None
    except Exception:
        return None, "conversion_failed"


def _process_smiles(args):
    smiles, info = args
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    record, reason = molecule_to_record(mol, info)
    if record is None:
        return None, reason, None, None
    return record, None, Chem.MolToSmiles(mol), flat_smiles(mol)

def sdf_graph_record(mol, info=QM9):
    kept = [a.GetIdx() for a in mol.GetAtoms() if info.explicit_h or a.GetAtomicNum() != 1]
    if len(kept) > info.max_atoms:
        return None, "too_many_atoms"
    symbols = [mol.GetAtomWithIdx(i).GetSymbol() for i in kept]
    if any(s not in info.atom_list for s in symbols):
        return None, "unsupported_element"
    new = {old: k for k, old in enumerate(kept)}
    atoms = np.zeros(info.max_atoms, dtype=np.uint8)
    atoms[: len(kept)] = [info.atom_list.index(s) for s in symbols]
    edges = np.zeros(info.num_edges, dtype=np.uint8)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i not in new or j not in new:
            continue
        if bond.GetBondType() not in info.bond_types:
            return None, "unsupported_bond"
        i, j = sorted((new[i], new[j]))
        edges[edge_position(i, j, info.max_atoms)] = info.bond_types.index(bond.GetBondType()) + 1
    return (atoms, len(kept), edges), None

def graph_molecule(record, info=QM9):
    atoms, n, edges = record
    mask = torch.arange(info.max_atoms) < n
    adj = edge_vector_to_adj(torch.from_numpy(edges).long()[None], info.max_atoms)[0]
    mol = build_mol_with_partial_charges(torch.from_numpy(atoms).long(), adj, mask, info)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol

def _process_sdf(args):
    mol, info = args
    RDLogger.DisableLog("rdApp.*")
    record, reason = sdf_graph_record(mol, info)    # forgot to change this call.
    if record is None:
        return None, reason, None, None
    graph_mol = graph_molecule(record, info)
    if graph_mol is None:
        return record, None, None, None
    if info.aromatic:  # SDF is kekulized -> take aromatic bonds RDKit registers in valid graph
        record = mol_to_arrays(graph_mol, info)
    return record, None, Chem.MolToSmiles(graph_mol), flat_smiles(graph_mol)

def _process_all(items, info, workers, fn=_process_smiles):
    jobs = ((item, info) for item in items)
    if workers <= 1:
        yield from map(fn, jobs)
        return
    with Pool(workers) as pool:
        yield from pool.imap(fn, jobs, chunksize=2000)


class _Collector:
    def __init__(self):
        self.atoms, self.counts, self.edges, self.smiles, self.flat, self.keep = [], [], [], [], [], []
        self.skipped, self.duplicates, self.invalid = Counter(), 0, 0

    def add(self, result, source_index, seen=None):
        record, reason, smiles, flat = result
        if record is None:
            self.skipped[reason] += 1
            return False
        if smiles is None:
            self.invalid += 1
        elif seen is not None:
            if flat in seen:
                self.duplicates += 1
                return False
            seen.add(flat)
        atoms, n, edges = record
        self.atoms.append(atoms)
        self.counts.append(n)
        self.edges.append(edges)
        self.smiles.append(smiles)
        self.flat.append(flat)
        self.keep.append(source_index)
        return True

    def tensors(self, max_atoms):
        counts = torch.tensor(self.counts)
        return (
            torch.from_numpy(np.stack(self.atoms)),
            torch.arange(max_atoms)[None, :] < counts[:, None],
            torch.from_numpy(np.stack(self.edges)),
        )

def _pyg_qm9():
    from torch_geometric.datasets import QM9 as PygQM9

    return PygQM9(root=DATA_DIR)

def load_qm9():
    ds = _pyg_qm9()
    return ds._data.smiles, ds._data.y

def load_qm9_sdf():
    ds = _pyg_qm9()
    raw = Path(ds.raw_dir)
    with open(raw / "uncharacterized.txt") as f:
        skip = {int(x.split()[0]) - 1 for x in f.read().split("\n")[9:-2]}
    suppl = Chem.SDMolSupplier(str(raw / "gdb9.sdf"), removeHs=False, sanitize=False)
    kept = [(i, mol) for i, mol in enumerate(suppl) if i not in skip]
    rows = [i for i, _ in kept]
    if not torch.equal(ds._data.idx, torch.tensor(rows)):
        raise RuntimeError("PyG QM9 targets are not aligned with gdb9.sdf; delete the processed PyG files and retry")
    return [mol for _, mol in kept], ds._data.y, rows, len(suppl)


def qm9_split_sizes(n, n_rows):
    n_train = min(n, round(n * QM9_TRAIN_SIZE / n_rows))
    n_test = min(n - n_train, int(QM9_TEST_FRACTION * n))
    return n_train, n - n_train - n_test, n_test


def qm9_split_rows(n_rows, seed=RANDOM_SEED):
    perm = list(range(n_rows))
    random.Random(seed).shuffle(perm)
    n_train, n_val, _ = qm9_split_sizes(n_rows, n_rows)
    return {"train": perm[:n_train], "val": perm[n_train:n_train + n_val], "test": perm[n_train + n_val:]}


def _build_qm9(info, subset_size, workers):
    mols, all_y, rows, n_rows = load_qm9_sdf()
    position = {row: k for k, row in enumerate(rows)}  # file row -> index into mols (characterized molecules only)
    targets = None
    if subset_size:
        targets = dict(zip(("train", "val", "test"), qm9_split_sizes(subset_size, n_rows)))
    col, parts, start = _Collector(), {}, 0
    for part, part_rows in qm9_split_rows(n_rows).items():
        order = [position[r] for r in part_rows if r in position]  # drops uncharacterized rows of this split
        if targets is not None and targets[part] == 0:
            order = []
        for k, result in zip(order, _process_all((mols[k] for k in order), info, workers, _process_sdf)):
            col.add(result, k)
            if targets is not None and len(col.atoms) - start >= targets[part]:
                break
        parts[part] = torch.arange(start, len(col.atoms))
        start = len(col.atoms)
    atoms, masks, edges = col.tensors(info.max_atoms)
    flat = [s for s in col.flat if s is not None]
    return {
        "atoms": atoms, "masks": masks, "edge_vecs": edges, "smiles": col.smiles,
        "train_flat": col.flat[: len(parts["train"])], "split": parts,
        "y": all_y[torch.tensor(col.keep)], "skipped": {"uncharacterized": n_rows - len(mols), **col.skipped},
        "skipped_duplicates": 0, "duplicate_graphs": len(flat) - len(set(flat)), "invalid_graphs": col.invalid,
    }


def _build_moses(info, workers):
    from digress.data.moses import load_moses_smiles

    col, parts, start = _Collector(), {}, 0
    for part in ("train", "val", "test"):  # val = test.csv, test = test_scaffolds.csv
        seen = set() if part == "train" else None  # just as a sanity check; MOSES data should be clean (de-duped) though
        for i, result in enumerate(_process_all(load_moses_smiles(part), info, workers)):
            col.add(result, i, seen)
        parts[part] = torch.arange(start, len(col.atoms))
        start = len(col.atoms)
        print(f"  moses/{part}: {len(parts[part])} molecules", flush=True)
    atoms, masks, edges = col.tensors(info.max_atoms)
    return {
        "atoms": atoms, "masks": masks, "edge_vecs": edges, "smiles": col.smiles,
        "train_flat": col.flat[: len(parts["train"])], "split": parts, "y": None,
        "skipped": dict(col.skipped), "skipped_duplicates": col.duplicates,
    }


def cache_path(name, subset_size=None, aromatic=None):
    aromatic = resolve_aromatic(name, aromatic)
    sub = f"_sub{subset_size}" if (subset_size and get_info(name).raw == "qm9") else ""
    return CACHE_DIR / f"{name}{sub}{'_arom' if aromatic else ''}_cache.pt"


def load_cache(name="qm9", subset_size=None, aromatic=None, workers=DATA_WORKERS):
    aromatic = resolve_aromatic(name, aromatic)
    path = cache_path(name, subset_size, aromatic)
    if Path(path).exists():
        cache = torch.load(path, weights_only=False)
        if cache.get("version") == CACHE_VERSION:
            return cache
    info = get_info(name, aromatic)
    print(f"building dataset cache {path} ...", flush=True)
    cache = _build_qm9(info, subset_size, workers) if info.raw == "qm9" else _build_moses(info, workers)
    cache.update(version=CACHE_VERSION, name=name, aromatic=bool(aromatic))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    print(f"cached {len(cache['atoms'])} molecules ({cache.get('invalid_graphs', 0)} of them rejected by RDKit), "
          f"skipped {sum(cache['skipped'].values())} ({cache['skipped']}) + {cache['skipped_duplicates']} "
          f"(duplicate graphs); {cache.get('duplicate_graphs', 0)} duplicate graphs kept", flush=True)
    return cache

def _label_column(y, label_property):
    if label_property not in QM9_TARGETS:
        raise ValueError(f"Unknown label property {label_property!r}; choose from {sorted(QM9_TARGETS)}")
    return y[:, QM9_TARGETS[label_property]].unsqueeze(-1).float()


def subsample(idx, cap, seed=RANDOM_SEED):
    if cap is None or len(idx) <= cap:
        return idx
    gen = torch.Generator().manual_seed(seed)
    return idx[torch.randperm(len(idx), generator=gen)[:cap].sort().values]

class EpochSampler:

    def __init__(self, idx, seed=RANDOM_SEED, epoch=0, position=0):
        self.idx, self.seed, self.epoch, self.position = idx, seed, epoch, position
        self._order = None

    @property
    def epoch_done(self):
        return self.position >= len(self.idx)

    @property
    def completed_epochs(self):
        return self.epoch + int(self.epoch_done)

    def _epoch_order(self):
        if self._order is None:
            gen = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
            self._order = self.idx[torch.randperm(len(self.idx), generator=gen)]
        return self._order

    def next(self, batch_size):
        if self.position >= len(self.idx):
            self.epoch, self.position, self._order = self.epoch + 1, 0, None
        batch = self._epoch_order()[self.position : self.position + batch_size]
        self.position += len(batch)
        return batch

    def state_dict(self):
        return {"seed": self.seed, "epoch": self.epoch, "position": self.position}


@dataclass
class GraphDataset:
    info: object
    atoms: torch.Tensor  # (N, max_atoms)
    masks: torch.Tensor  # (N, max_atoms)
    edge_vecs: torch.Tensor  # (N, num_edges), upper triangle row-major ; atoms, masks, edge_vecs of type uint8, bool, uint8, respectively.
    smiles: list             # None for a QM9 graph RDKit rejects
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    test_idx: torch.Tensor
    train_flat: list = field(repr=False, default_factory=list)
    meta: dict = field(repr=False, default_factory=dict)
    y: torch.Tensor = None
    y_mean: torch.Tensor = None
    y_std: torch.Tensor = None

    def __len__(self):
        return len(self.atoms)

    @property
    def name(self):
        return self.info.name

    @cached_property
    def train_smiles_flat(self):
        return set(self.train_flat) - {None}

    def batch(self, idx):
        return (
            self.atoms[idx].long(),
            self.masks[idx],
            self.edge_vecs[idx].long(),
            (self.y[idx] if self.y is not None else None),
        )

    def graphs(self, idx):
        return (self.atoms[idx].long(), edge_vector_to_adj(self.edge_vecs[idx].long(), self.info.max_atoms),
                self.masks[idx])


def get_dataset(name="qm9", subset_size=None, aromatic=None, label_property=None):
    return _get_dataset(name, subset_size, resolve_aromatic(name, aromatic), label_property)


@lru_cache(maxsize=None)
def _get_dataset(name, subset_size, aromatic, label_property):
    info = get_info(name, aromatic)
    cache = load_cache(name, subset_size, aromatic)
    split = cache["split"]
    train_idx = split["train"]
    if name == "moses" and subset_size:
        train_idx = subsample(train_idx, subset_size)
    train_flat = cache["train_flat"]
    if len(train_idx) != len(split["train"]):
        position = {int(k): p for p, k in enumerate(split["train"].tolist())}
        train_flat = [train_flat[position[k]] for k in train_idx.tolist()]
    data = GraphDataset(
        info, cache["atoms"], cache["masks"], cache["edge_vecs"], cache["smiles"], train_idx, split["val"],
        split["test"], train_flat,
        meta={"skipped": cache["skipped"], "skipped_duplicates": cache["skipped_duplicates"], "y_all": cache["y"],
              "duplicate_graphs": cache.get("duplicate_graphs", 0),
              "invalid_graphs": cache.get("invalid_graphs", 0), "subset_size": subset_size},
    )
    if label_property is not None:
        if cache["y"] is None:
            raise ValueError(f"dataset {name!r} has no labels; unset LABEL_PROPERTY")
        data.y = _label_column(cache["y"], label_property)
        data.y_mean, data.y_std = data.y[train_idx].mean(0), data.y[train_idx].std(0)
    return data
