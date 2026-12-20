"""
structural and molecular features according to DiGress-main/src/diffusion/extra_features.py. The
reference uses structural "all" + molecular for QM9 and MOSES: `--extra-features all --molecular-features`.
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from digress.features.molecular import MolecularFeatures
from digress.features.structural import StructuralFeatures

STRUCTURAL = ("none", "cycles", "eigenvalues", "all")
# (dx, de, dy) each of the feature groups adds
FEATURE_DIMS = {
    "cycles": (3, 0, 5),
    "eigenvalues": (3, 0, 11),
    "all": (6, 0, 11),
    "molecular": (2, 0, 1),
}


@dataclass(frozen=True)
class FeatureConfig:
    structural: str = "none"
    molecular: bool = False
    node_index: bool = False

    def __post_init__(self):
        if self.structural not in STRUCTURAL:
            raise ValueError(f"unknown structural features {self.structural!r}; choose from {STRUCTURAL}")

    @classmethod
    def from_dict(cls, d):
        return cls(**(d or {}))

    def to_dict(self):
        return asdict(self)

    @property
    def any(self):
        return self.structural != "none" or self.molecular or self.node_index


class ExtraFeatures(nn.Module):

    def __init__(self, config, info):
        super().__init__()
        self.config, self.info = config, info
        self.structural = StructuralFeatures(config.structural, info.max_atoms) if config.structural != "none" else None
        self.molecular = MolecularFeatures(info) if config.molecular else None

    @property
    def dims(self):
        dx = self.info.max_atoms if self.config.node_index else 0
        de = dy = 0
        groups = ([self.config.structural] if self.structural is not None else []) + \
                 (["molecular"] if self.molecular is not None else [])
        for group in groups:
            gx, ge, gy = FEATURE_DIMS[group]
            dx, de, dy = dx + gx, de + ge, dy + gy
        return dx, de, dy

    def forward(self, X, E, node_mask):
        bs, n = node_mask.shape
        dtype = X.dtype
        xs, ys = [], []
        with torch.no_grad(), torch.autocast(device_type=X.device.type, enabled=False):
            Xf, Ef = X.float(), E.float()
            if self.config.node_index:
                eye = torch.eye(n, self.info.max_atoms, device=X.device, dtype=Xf.dtype)
                xs.append(eye.expand(bs, -1, -1) * node_mask.unsqueeze(-1))
            if self.structural is not None:
                x_s, y_s = self.structural(Ef, node_mask)
                xs.append(x_s)
                ys.append(y_s)
            if self.molecular is not None:
                x_m, y_m = self.molecular(Xf, Ef)
                xs.append(x_m)
                ys.append(y_m)
        x_extra = torch.cat([x.to(dtype) for x in xs], -1) if xs else X.new_zeros(bs, n, 0)
        y_extra = torch.cat([y.to(dtype) for y in ys], -1) if ys else X.new_zeros(bs, 0)
        return x_extra, E.new_zeros(bs, n, n, 0), y_extra

