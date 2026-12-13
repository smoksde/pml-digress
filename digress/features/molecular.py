"""Molecular features of the noisy graphs.
(see src/diffusion/extra_features_molecular.py of DiGress author's code)
batches padded to largest graph as in reference, every padding node counts as first node type of dataset (qm9-> C)
"""
import torch
import torch.nn as nn


class MolecularFeatures(nn.Module):
    """X: [charge, valency] (bs, n, 2),
    y: [molecular weight / max_weight] (bs, 1)"""

    def __init__(self, info):
        super().__init__()
        self.register_buffer("valences", torch.tensor(info.default_valence, dtype=torch.float32), persistent=False)
        self.register_buffer("orders", torch.tensor(info.bond_orders, dtype=torch.float32), persistent=False)
        self.register_buffer("weights", torch.tensor(info.atom_weights, dtype=torch.float32), persistent=False)
        self.max_weight = float(info.max_weight)

    def forward(self, X, E):
        valency = (E * self.orders).argmax(dim=-1).sum(dim=-1)  # ValencyFeature (bs, n)
        normal = (X * self.valences).argmax(dim=-1)             # ChargeFeature: atom type index, argmax (cf. ref. code)
        charge = normal - valency
        weight = self.weights[X.argmax(dim=-1)].sum(dim=-1, keepdim=True) / self.max_weight  # WeightFeature
        return torch.stack((charge, valency), dim=-1).to(X.dtype), weight.to(X.dtype)
