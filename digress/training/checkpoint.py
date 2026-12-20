"""
changes:

a run has data, settings and the info and T properties.

SETTING_KEYS saved at ckpt["settings"]

resolve_settings() sets None values to not given/ specified, using the defaults and passed values if any.

LEGACY_SETTINGS for Milestone 1 QM9 setting

make_optimizer adds like in authors' code AdamW with amsgrad (for consistency, might not be needed if clipping grad.)

load_for_sampling() replaced by load_run() taking a path as argument, returning a complete run in eval. modew
"""

from dataclasses import dataclass, field
from pathlib import Path

import torch

from digress.config import (
    DEVICE,
    DIFFUSION_STEPS,
    LABEL_PROPERTY,
    LEGACY_DIFFUSION_STEPS,
    QM9_SUBSET_SIZE,
    TRANSITION,
    WEIGHT_DECAY,
)
from digress.data.dataset import EpochSampler, get_dataset
from digress.data.info import resolve_aromatic
from digress.data.marginals import bootstrap_stats
from digress.diffusion.discrete import make_diffusions
from digress.features import FeatureConfig
from digress.models.registry import create_model, new_model_config

MARGINAL_KEYS = ("atom_marginal", "bond_marginal", "atom_count_dist")

SELECTION = "val_nll"  # what the epoch checkpoints are ranked by (earlier runs: val CE, kept as best.pt)

# settings that define a run and are stored in its checkpoint, a resumed run must not change them
SETTING_KEYS = ("dataset", "subset_size", "aromatic", "label_property", "diffusion_steps", "transition", "optimizer",
                "weight_decay")
# Milestone 1 settings
LEGACY_SETTINGS = {"dataset": "qm9", "subset_size": QM9_SUBSET_SIZE, "aromatic": False, "label_property": None,
                   "diffusion_steps": LEGACY_DIFFUSION_STEPS, "transition": "marginal", "optimizer": "adam",
                   "weight_decay": 0.0}


def default_settings(model_type):
    return {"dataset": "qm9", "subset_size": None, "aromatic": None, "label_property": LABEL_PROPERTY,
            "diffusion_steps": DIFFUSION_STEPS, "transition": TRANSITION,
            "optimizer": "adamw" if model_type == "digress" else "adam",
            "weight_decay": WEIGHT_DECAY if model_type == "digress" else 0.0}


@dataclass
class Run:
    model: torch.nn.Module
    opt: torch.optim.Optimizer
    model_config: dict
    marginals: dict
    atom_diffusion: object
    bond_diffusion: object
    data: object
    settings: dict = field(default_factory=dict)
    start_epoch: int = 0    # 0 for new run
    # (val NLL, epoch) of the epoch_XXXX.pt checkpoints kept the best first (training.loop.update_top_k)
    top_k: list = field(default_factory=list)
    last_full_val: tuple = None  # (val NLL, epoch) of the last validation on the whole val split
    sampler: EpochSampler = None    # train batches; created by method train() for new run, and restored when resuming

    @property
    def info(self):
        return self.data.info

    @property
    def T(self):
        return self.atom_diffusion.T


def checkpoint_settings(ckpt):
    if "settings" in ckpt:
        return {**LEGACY_SETTINGS, **ckpt["settings"]}
    # Milestone 1 checkpoint: only label was stored (its "optimizer" is optimizer state)
    return {**LEGACY_SETTINGS, "label_property": ckpt.get("label_property")}


def resolve_settings(requested, ckpt, model_type):
    requested = {k: v for k, v in (requested or {}).items() if v is not None}
    if ckpt is None:
        settings = {**default_settings(model_type), **requested}
        settings["aromatic"] = resolve_aromatic(settings["dataset"], settings["aromatic"])  # None: dataset default
        return settings
    settings = checkpoint_settings(ckpt)
    conflicts = {k: (settings[k], v) for k, v in requested.items() if settings.get(k) != v}
    if conflicts:
        raise ValueError(f"cannot resume with different settings (checkpoint, requested): {conflicts}; "
                         "use a new run name")
    return settings

def features_conflict(ckpt, features):
    """(stored, requested) extra features if resumed run's features wanted it was not built with, else None.
    Nothing requested, so None or no feature enabled never conflicts and the architecture comes from checkpoint"""
    if ckpt is None or features is None or not features.any:
        return None
    stored = FeatureConfig.from_dict(ckpt.get("model_config", {}).get("params", {}).get("features"))
    return None if stored == features else (stored, features)


def make_optimizer(model, name, lr, weight_decay):
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, amsgrad=True, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name!r}")


def load_checkpoint(path):
    path = Path(path)   # if cli passes path as str
    if not path.exists():
        return None
    return torch.load(path, map_location=DEVICE, weights_only=False)

def is_step_based(ckpt):
    return ckpt is not None and "epoch" not in ckpt and "step" in ckpt

def save_checkpoint(path, run, epoch, logger_window=None):
    torch.save(
        {
            "model": run.model.state_dict(),
            "model_config": run.model_config,
            "settings": run.settings,
            "label_property": run.settings["label_property"],
            "y_mean": run.data.y_mean,
            "y_std": run.data.y_std,
            "optimizer": run.opt.state_dict(),
            **run.marginals,
            "epoch": epoch,
            "selection": SELECTION,
            "top_k": [list(entry) for entry in run.top_k],
            # val NLL of the last full validation up to this checkpoint and its epoch (None before the first one)
            "val_nll": run.last_full_val[0] if run.last_full_val else None,
            "val_nll_epoch": run.last_full_val[1] if run.last_full_val else None,
            "sampler": run.sampler.state_dict() if run.sampler is not None else None,
            "logger_window": logger_window,
        },
        path,
    )



def build_run(ckpt, lr, settings=None, model_type=None, hidden_dim=None, n_layers=None, dropout=None, features=None,
              n_heads=None):
    """Rebuilds a run from a checkpoint, or creates a new one from `settings` (see resolve_settings)."""
    if ckpt is not None:
        settings = checkpoint_settings(ckpt) if settings is None else settings
    data = get_dataset(settings["dataset"], settings["subset_size"], settings["aromatic"], settings["label_property"])
    if ckpt is not None:
        model_config = ckpt["model_config"]
    else:
        y_dim = 1 if settings["label_property"] else 0
        model_config = new_model_config(model_type, settings["dataset"], settings["diffusion_steps"], y_dim,
                                        hidden_dim, n_layers, dropout, features, n_heads)
    model = create_model(model_config, data.info).to(DEVICE)
    opt = make_optimizer(model, settings["optimizer"], lr, settings["weight_decay"])
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        for group in opt.param_groups:  # the learning rate is a training argument, not part of the run
            group["lr"] = lr
        marginals = {k: ckpt[k] for k in MARGINAL_KEYS}
    else:
        marginals = dict(zip(MARGINAL_KEYS, bootstrap_stats(data)))
    run = Run(model, opt, model_config, marginals,
              *make_diffusions(marginals, settings["transition"], settings["diffusion_steps"]), data, settings)
    if ckpt is not None:  # step-based checkpoints (no "epoch") still load for evaluation; api refuses to resume them
        run.start_epoch = ckpt.get("epoch", 0)
        # checkpoints of runs that ranked by val CE (best.pt, no "selection") start an empty val-NLL ranking
        if ckpt.get("selection") == SELECTION:
            run.top_k = [tuple(entry) for entry in ckpt.get("top_k", [])]
            if ckpt.get("val_nll") is not None:
                run.last_full_val = (ckpt["val_nll"], ckpt["val_nll_epoch"])
        if ckpt.get("sampler"):  # continue the interrupted epoch in the same order
            run.sampler = EpochSampler(data.train_idx, **ckpt["sampler"])
    return run


def load_run(path):
    """Run from a checkpoint file, model in eval mode (when sampling/ evaluating)"""
    ckpt = load_checkpoint(path)
    if ckpt is None:
        raise FileNotFoundError(path)
    run = build_run(ckpt, lr=0.0)
    run.model.eval()
    return ckpt, run
