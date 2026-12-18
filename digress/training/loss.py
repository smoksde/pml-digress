"""
changes: class counts from run.info, label normalization from run.data
"""

import torch
import torch.nn.functional as F

from digress.config import DEVICE
from digress.data.graphs import edge_mask_from_nodes, trim_padding
#from digress.diffusion.discrete import noise_graph
from digress.models.conditioning import normalize


def _masked_mean(values, mask):
    mask = mask.float()
    return (values * mask).sum() / mask.sum().clamp(min=1)


def compute_loss(atom_logits, bond_logits, atoms0, bonds0, node_mask, edge_mask, edge_weight=1.0):
    atom_ce = F.cross_entropy(atom_logits.flatten(0, 1), atoms0.flatten(), reduction="none")
    bond_ce = F.cross_entropy(bond_logits.flatten(0, 1), bonds0.flatten(), reduction="none")
    atom_loss = _masked_mean(atom_ce.view_as(atoms0), node_mask)
    bond_loss = _masked_mean(bond_ce.view_as(bonds0), edge_mask)
    return atom_loss + edge_weight * bond_loss, atom_loss, bond_loss

def _class_bce_sums(logits, target, mask):
    """Per class k: sum over the masked entries of the binary cross-entropy of softmax(logits)[k] against
    (target == k), as torch.nn.BCELoss(reduction="sum") (log terms clamped at -100).
    Returns (K,) sums and the number of masked entries"""
    logp = F.log_softmax(logits.float(), dim=-1)
    log1mp = torch.log1p(-logp.exp().clamp(max=1.0)).clamp(min=-100)
    onehot = F.one_hot(target, logits.shape[-1]).float()
    bce = -(onehot * logp.clamp(min=-100) + (1 - onehot) * log1mp)
    mask = mask.reshape(-1, 1).float()
    return (bce.reshape(-1, bce.shape[-1]) * mask).sum(0), mask.sum()


@torch.no_grad()
def per_class_ce_sums(atom_logits, bond_logits, atoms0, bonds0, node_mask, edge_mask):
    """Running-total ingredients of the reference's per-class training CE: one binary CE per atom type and bond type,
    averaged over all real atoms / atom pairs of the epoch). Returns [sum per atom type (A), sum per bond type (B),
    number of atoms, number of atom pairs]"""
    atom_sums, n_atoms = _class_bce_sums(atom_logits.detach(), atoms0, node_mask.bool())
    bond_sums, n_edges = _class_bce_sums(bond_logits.detach(), bonds0, edge_mask.bool())
    return torch.cat([atom_sums, bond_sums, n_atoms.reshape(1), n_edges.reshape(1)])

def prepare_batch(run, batch):
    """(atoms0, mask0, bonds0, y0) of a GraphDataset batch on DEVICE. Models with `pads_to_batch_max` get
    batch cut to largest graph in batch, like reference (before: always padded every batch to max atoms of dataset)"""
    atoms0, mask0, bonds0, y0 = batch
    if getattr(run.model, "pads_to_batch_max", False):
        atoms0, mask0, bonds0 = trim_padding(atoms0, mask0, bonds0)
    return tuple(None if v is None else v.to(DEVICE) for v in (atoms0, mask0, bonds0, y0))


def noise_classes(run, atoms0, bonds0, t):
    """Integer z_t ~ q(z_t | x0) of atoms and upper-triangle bonds; padding entries are noised too, masked later)"""
    t = torch.as_tensor(t, device=atoms0.device).long().expand(atoms0.shape[0])
    return run.atom_diffusion.q_sample(atoms0, t), run.bond_diffusion.q_sample(bonds0, t)


def forward_noisy(run, atoms_t, bonds_t, mask0, y0, t):
    """Model logits for a noisy graph given as integer classes, padding atoms / pairs become zero rows"""
    mask0 = mask0.bool()
    X = F.one_hot(atoms_t, run.info.num_atom_types).float() * mask0.unsqueeze(-1)
    E = F.one_hot(bonds_t, run.info.num_bond_types).float() * edge_mask_from_nodes(mask0).unsqueeze(-1)
    y_in = normalize(y0, run.data.y_mean, run.data.y_std) if run.model.y_dim else None
    t = torch.as_tensor(t, device=X.device).long().expand(X.shape[0])
    return run.model(X, E, y_in, t)


def predict(run, batch, t):
    """Model prediction of the clean graph from a noised batch, the returned targets and masks have the (trimmed) size
    the model saw"""
    atoms0, mask0, bonds0, y0 = prepare_batch(run, batch)
    atoms_t, bonds_t = noise_classes(run, atoms0, bonds0, t)
    atom_logits, bond_logits = forward_noisy(run, atoms_t, bonds_t, mask0, y0, t)
    return atom_logits, bond_logits, atoms0, bonds0, mask0, edge_mask_from_nodes(mask0.bool())


def denoise_loss(run, batch, t, edge_weight):
    return compute_loss(*predict(run, batch, t), edge_weight)

