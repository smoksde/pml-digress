"""
Some changes allowing for new MOSES dataset:


get_dataset() now takes a dataset `name` so more than just QM9 data

QM9: keep using same splits ratio but: using all data, for subset of 50000

use get_dataset(subset_size=50000, ...)

MOSES: already provided splits by the authors/ github repo for the paper.

For MOSES cache/ u8tin tensors rather than long (might change to long..)
also, store the split indicess once.

For MOSES, --subset_size gives a view rather than generating a specific cache

subsample() method for an order-preserving, seeded sampling whenever we would have to 
iterate over all molecules for eval
"""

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
    RANDOM_SEED,
    TRAIN_FRACTION,
    VAL_FRACTION,
)
from digress.data.chem import build_mol_with_partial_charges, edge_position, flat_smiles, mol_to_arrays
from digress.data.graphs import edge_vector_to_adj
from digress.data.info import QM9, get_info

CACHE_VERSION = 5   # local ver. 4, from 81/9/10 to 80/10/10 split -> ver. 5 (current)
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


#def _process_all(smiles, info, workers):       # new for SDF, see few methods down below
#    jobs = ((s, info) for s in smiles)
#    if workers <= 1:
#        yield from map(_process_smiles, jobs)
#        return
#    with Pool(workers) as pool:
#        yield from pool.imap(_process_smiles, jobs, chunksize=2000)

def sdf_heavy_atom_record(mol, info=QM9):
    """Heavy atom graph of unsanitized gdb9.sdf molecule, built just as in DiGress (authors' reference impl.).
    Builds QM9 without hydrogens.
    See/src/datasets/qm9_dataset.py in reference impl.: elements and bonds exactly as written in the file, H atoms and their
    bonds dropped, formal charges ignored, no chemical validity check.
    Returns the record or None plus a reason."""
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    if len(heavy) > info.max_atoms:
        return None, "too_many_atoms"
    symbols = [mol.GetAtomWithIdx(i).GetSymbol() for i in heavy]
    if any(s not in info.atom_list for s in symbols):
        return None, "unsupported_element"
    new = {old: k for k, old in enumerate(heavy)}
    atoms = np.zeros(info.max_atoms, dtype=np.uint8)
    atoms[: len(heavy)] = [info.atom_list.index(s) for s in symbols]
    edges = np.zeros(info.num_edges, dtype=np.uint8)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i not in new or j not in new:
            continue
        if bond.GetBondType() not in info.bond_types:
            return None, "unsupported_bond"
        i, j = sorted((new[i], new[j]))
        edges[edge_position(i, j, info.max_atoms)] = info.bond_types.index(bond.GetBondType()) + 1
    return (atoms, len(heavy), edges), None

def graph_molecule(record, info=QM9):
    """Sanitized RDKit molecule of a record under 'relaxed' construction (-> neutral atoms, +1 on an N/O/S atom with
    one bond too many), or None if RDKit rejects it."""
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
    """Like _process_smiles method above: a graph RDKit rejects is kept(!), with -->> None <<-- for its SMILES."""
    mol, info = args
    RDLogger.DisableLog("rdApp.*")
    record, reason = sdf_heavy_atom_record(mol, info)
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



#also adjustments here::
class _Collector:
    def __init__(self):
        self.atoms, self.counts, self.edges, self.smiles, self.flat, self.keep = [], [], [], [], [], []
        #self.skipped, self.duplicates = Counter(), 0
        self.skipped, self.duplicates, self.invalid = Counter(), 0, 0

    def add(self, result, source_index, seen=None):
        record, reason, smiles, flat = result
        if record is None:
            self.skipped[reason] += 1
            return False
        #if seen is not None:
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

# splitting some functionality:
#def load_qm9():
#    from torch_geometric.datasets import QM9 as PygQM9
#
#    ds = PygQM9(root=DATA_DIR)
#    return ds._data.smiles, ds._data.y
def _pyg_qm9():
    """On first use get Data / if not there (mainly for local, data is on cluster)"""
    from torch_geometric.datasets import QM9 as PygQM9

    return PygQM9(root=DATA_DIR)

def load_qm9():
    """compatability MS1"""
    ds = _pyg_qm9()
    return ds._data.smiles, ds._data.y

def load_qm9_sdf():
    """From SDF files, uncharacterized roughly 3k molecules left out; unsanitized with explicit H, and PyG's targets (row k
    associated to molecule k). """
    ds = _pyg_qm9()
    raw = Path(ds.raw_dir)
    with open(raw / "uncharacterized.txt") as f:
        skip = {int(x.split()[0]) - 1 for x in f.read().split("\n")[9:-2]}
    suppl = Chem.SDMolSupplier(str(raw / "gdb9.sdf"), removeHs=False, sanitize=False)
    kept = [(i, mol) for i, mol in enumerate(suppl) if i not in skip]
    if not torch.equal(ds._data.idx, torch.tensor([i for i, _ in kept])):
        raise RuntimeError("PyG QM9 targets are not aligned with gdb9.sdf; delete the processed PyG files and retry")
    return [mol for _, mol in kept], ds._data.y, len(skip)


#def _split_indices(
#        n, train_fraction=TRAIN_FRACTION, val_fraction=VAL_FRACTION, seed=RANDOM_SEED
#):
#    perm = list(range(n))
#    random.Random(seed).shuffle(perm)
#    n_train = int(n * train_fraction)
#    n_val = int(n_train * val_fraction)
#    train, test = perm[:n_train], perm[n_train:]
#    return torch.tensor(train[n_val:]), torch.tensor(train[:n_val]), torch.tensor(test)
def _split_indices(n, train_fraction=TRAIN_FRACTION, val_fraction=VAL_FRACTION, seed=RANDOM_SEED
):
    perm = list(range(n))
    random.Random(seed).shuffle(perm)
    n_train, n_val = int(n * train_fraction), int(n * val_fraction)
    val, train, test = perm[:n_val], perm[n_val:n_val + n_train], perm[n_val + n_train:]
    return torch.tensor(train), torch.tensor(val), torch.tensor(test)


#def _build_qm9(info, subset_size, workers):
#    """Same as MS1: shuffle w/ seed, filter, drop dupes, rnd split but by default over whole dataset;
#    Use --subset_size to override and get the M1 data for value 50000.
#    """
#    all_smiles, all_y = load_qm9()
#    order = list(range(len(all_smiles)))
#    random.Random(RANDOM_SEED).shuffle(order)
#    col, seen = _Collector(), set()
#    for i, result in zip(order, _process_all((all_smiles[i] for i in order), info, workers)):
#        col.add(result, i, seen)
#        if subset_size and len(col.atoms) >= subset_size:
#            break
#    atoms, masks, edges = col.tensors(info.max_atoms)
#    train_idx, val_idx, test_idx = _split_indices(len(atoms))
#    return {
#        "atoms": atoms, "masks": masks, "edge_vecs": edges, "smiles": col.smiles,
#        "train_flat": [col.flat[i] for i in train_idx.tolist()],
#        "split": {"train": train_idx, "val": val_idx, "test": test_idx},
#        "y": all_y[torch.tensor(col.keep)], "skipped": dict(col.skipped), "skipped_duplicates": col.duplicates,
#    }

def _build_qm9(info, subset_size, workers):
    """QM9 without hydrogens, closer to way authors' reference builds it. Shuffle with the
    seed, drop duplicate graphs, random 80/10/10 split now rather than old 81/9/10. subset_size keeps first N
    molecules of the shuffle.
    Graphs RDKit rejects are kept with None as their SMILES."""
    mols, all_y, n_uncharacterized = load_qm9_sdf()
    order = list(range(len(mols)))
    random.Random(RANDOM_SEED).shuffle(order)
    col, seen = _Collector(), set()
    for i, result in zip(order, _process_all((mols[i] for i in order), info, workers, _process_sdf)):
        col.add(result, i, seen)
        if subset_size and len(col.atoms) >= subset_size:
            break
    atoms, masks, edges = col.tensors(info.max_atoms)
    train_idx, val_idx, test_idx = _split_indices(len(atoms))
    return {
        "atoms": atoms, "masks": masks, "edge_vecs": edges, "smiles": col.smiles,
        "train_flat": [col.flat[i] for i in train_idx.tolist()],
        "split": {"train": train_idx, "val": val_idx, "test": test_idx},
        "y": all_y[torch.tensor(col.keep)], "skipped": {"uncharacterized": n_uncharacterized, **col.skipped},
        "skipped_duplicates": col.duplicates, "invalid_graphs": col.invalid,
    }


def _build_moses(info, workers):
    from digress.data.moses import load_moses_smiles

    col, parts, start = _Collector(), {}, 0
    for split, part in (("train", "train"), ("test_scaffolds", "val"), ("test", "test")):
        seen = set() if part == "train" else None  # just as a sanity check; MOSES data should be clean (de-duped) though
        for i, result in enumerate(_process_all(load_moses_smiles(split), info, workers)):
            col.add(result, i, seen)
        parts[part] = torch.arange(start, len(col.atoms))
        start = len(col.atoms)
        print(f"  moses/{split}: {len(parts[part])} molecules", flush=True)
    atoms, masks, edges = col.tensors(info.max_atoms)
    return {
        "atoms": atoms, "masks": masks, "edge_vecs": edges, "smiles": col.smiles,
        "train_flat": col.flat[: len(parts["train"])], "split": parts, "y": None,
        "skipped": dict(col.skipped), "skipped_duplicates": col.duplicates,
    }


def cache_path(name, subset_size=None, aromatic=False):
    sub = f"_sub{subset_size}" if (subset_size and name == "qm9") else ""  # MOSES --subset_size gives view of full /cache file
    return CACHE_DIR / f"{name}{sub}{'_arom' if aromatic else ''}_cache.pt"


#def load_cache(name="qm9", subset_size=None, aromatic=False, workers=DATA_WORKERS):
#    path = cache_path(name, subset_size, aromatic)
#    if Path(path).exists():
#        cache = torch.load(path, weights_only=False)
#        if cache.get("version") == CACHE_VERSION:
#            return cache
#    info = get_info(name, aromatic)
#    print(f"building dataset cache {path} ...", flush=True)
#    cache = _build_qm9(info, subset_size, workers) if name == "qm9" else _build_moses(info, workers)
#    cache.update(version=CACHE_VERSION, name=name, aromatic=bool(aromatic))
#    Path(path).parent.mkdir(parents=True, exist_ok=True)
#    torch.save(cache, path)
#    print(f"cached {len(cache['atoms'])} molecules, skipped {sum(cache['skipped'].values())} (filter: "
#          f"{cache['skipped']}) + {cache['skipped_duplicates']} (duplicate graphs)", flush=True)
#    return cache
def load_cache(name="qm9", subset_size=None, aromatic=False, workers=DATA_WORKERS):
    path = cache_path(name, subset_size, aromatic)
    if Path(path).exists():
        cache = torch.load(path, weights_only=False)
        if cache.get("version") == CACHE_VERSION:
            return cache
    info = get_info(name, aromatic)
    print(f"building dataset cache {path} ...", flush=True)
    cache = _build_qm9(info, subset_size, workers) if name == "qm9" else _build_moses(info, workers)
    cache.update(version=CACHE_VERSION, name=name, aromatic=bool(aromatic))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    print(f"cached {len(cache['atoms'])} molecules ({cache.get('invalid_graphs', 0)} of them rejected by RDKit), "
          f"skipped {sum(cache['skipped'].values())} ({cache['skipped']}) + {cache['skipped_duplicates']} "
          f"(duplicate graphs)", flush=True)
    return cache

def _label_column(y, label_property):
    if label_property not in QM9_TARGETS:
        raise ValueError(f"Unknown label property {label_property!r}; choose from {sorted(QM9_TARGETS)}")
    return y[:, QM9_TARGETS[label_property]].unsqueeze(-1).float()


def subsample(idx, cap, seed=RANDOM_SEED):
    """Order-preserving, seeded subset of maximum `cap` indices; all of them if cap is None"""
    if cap is None or len(idx) <= cap:
        return idx
    gen = torch.Generator().manual_seed(seed)
    return idx[torch.randperm(len(idx), generator=gen)[:cap].sort().values]

class EpochSampler:
    """Train batches like a shuffled PyTorch DataLoader serves them (DiGress authors' reference code using DataLoader
     from PyG with: shuffle=True, drop_last=False): every epoch uses a new random order of all indices, each index
    used exactly once per epoch (no replacement!).
    The order of epoch e depends only on (seed, e), so state_dict() is enough to resume exactly
    where training stopped, even with a different batch sizes (2h jobs, continuation...)"""

    def __init__(self, idx, seed=RANDOM_SEED, epoch=0, position=0):
        self.idx, self.seed, self.epoch, self.position = idx, seed, epoch, position
        self._order = None

    def _epoch_order(self):
        if self._order is None:
            gen = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
            self._order = self.idx[torch.randperm(len(self.idx), generator=gen)]
        return self._order

    def next(self, batch_size):
        """Indices of the next batch; starts a new epoch (new order) once the current one is used up."""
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

    #def sample_batch(self, batch_size):
    #    return self.batch(self.train_idx[torch.randint(0, len(self.train_idx), (batch_size,))])


@lru_cache(maxsize=None)
def get_dataset(name="qm9", subset_size=None, aromatic=False, label_property=None):
    """--subset_size: QM9 -> first N shuffle (seeded), each has own cache now;
                      MOSES -> seeded subset of official train split (val/test split stay complete; evaluation caps them separately)
    """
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
              "invalid_graphs": cache.get("invalid_graphs", 0), "subset_size": subset_size},
    )
    if label_property is not None:
        if cache["y"] is None:
            raise ValueError(f"dataset {name!r} has no labels; unset LABEL_PROPERTY")
        data.y = _label_column(cache["y"], label_property)
        data.y_mean, data.y_std = data.y[train_idx].mean(0), data.y[train_idx].std(0)
    return data
