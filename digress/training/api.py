"""One entry point for training, shared by `python -m digress.cli.train` and `train_apply.train_apply`."""
import random
from dataclasses import asdict, replace

import torch

from digress.config import (
    BATCH_SIZE,
    DEFAULT_MODEL,
    DIGRESS_TRAIN_PRESETS,
    EVAL_SAMPLES,
    LEARNING_RATE,
    REFERENCE_SIZE,
    RUNS_DIR,
    SAMPLE_INTERVAL,
    TRAIN_EPOCHS,
    VAL_INTERVAL,
    VAL_SIZE,
)
from digress.features import FeatureConfig
from digress.report.logger import RunLogger
from digress.training.checkpoint import build_run, features_conflict, is_step_based, load_checkpoint, resolve_settings
from digress.training.loop import TrainConfig, train, val_ts


def run_description(run, run_name, cfg):
    data = run.data
    return {"run_name": run_name, **asdict(cfg), **run.settings,
            "dataset_key": data.info.key, "model": run.model_config, "max_atoms": data.info.max_atoms,
            "train_molecules": len(data.train_idx), "val_molecules": len(data.val_idx),
            "test_molecules": len(data.test_idx), "reference_size": REFERENCE_SIZE,
            "parameters": sum(p.numel() for p in run.model.parameters()),
            "train_bonds_per_mol": (data.edge_vecs[data.train_idx[:20_000]] > 0).sum(1).float().mean().item(),
            "resumed_from_epoch": run.start_epoch}


def _fill_defaults(cfg, model_type, dataset):
    """cfg with lr / batch_size / epochs = None replaced by the model's defaults, and val_size / val_interval /
    sample_interval / eval_samples = None by the dataset's (the same for every model)."""
    preset = DIGRESS_TRAIN_PRESETS[dataset] if model_type == "digress" else {"lr": LEARNING_RATE,
                                                                             "batch_size": BATCH_SIZE,
                                                                             "epochs": TRAIN_EPOCHS}
    return replace(cfg, lr=preset["lr"] if cfg.lr is None else cfg.lr,
                   batch_size=preset["batch_size"] if cfg.batch_size is None else cfg.batch_size,
                   epochs=preset["epochs"] if cfg.epochs is None else cfg.epochs,
                   val_size=VAL_SIZE[dataset] if cfg.val_size is None else cfg.val_size,
                   val_interval=VAL_INTERVAL[dataset] if cfg.val_interval is None else cfg.val_interval,
                   sample_interval=SAMPLE_INTERVAL[dataset] if cfg.sample_interval is None else cfg.sample_interval,
                   eval_samples=EVAL_SAMPLES[dataset] if cfg.eval_samples is None else cfg.eval_samples)


def run_training(run_name, cfg=None, *, model=None, dataset=None, subset_size=None, aromatic=None,
                 diffusion_steps=None, transition=None, optimizer=None, weight_decay=None, hidden_dim=None,
                 n_layers=None, dropout=None, features=None, n_heads=None, runs_dir=RUNS_DIR):
    """Trains (or resumes) outputs/runs/<run_name>. Arguments left as None take the checkpoint's value when
    resuming and the defaults otherwise; cfg fields left as None (lr, batch_size, epochs, val_size, val_interval,
    sample_interval, eval_samples) take the model/dataset presets. Runs of the former step-based training loop cannot be resumed.
    Model arguments (model, hidden_dim, n_layers, n_heads, dropout, features) only apply to new runs; asking a resumed run for
    a different model or for extra features it was not built with is an error.
    Returns (run, run_dir, finished)."""
    cfg = cfg or TrainConfig(lr=None, batch_size=None)
    run_dir = runs_dir / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    ckpt = load_checkpoint(run_dir / "checkpoints" / "last.pt")
    if is_step_based(ckpt):
        raise ValueError(f"run {run_name!r} was trained by the former step-based loop (checkpoint at step "
                         f"{ckpt['step']}); it can still be evaluated, but training continues in epochs: use a new "
                         "run name")
    model_type = ckpt["model_config"]["type"] if ckpt is not None else (model or DEFAULT_MODEL)
    if ckpt is not None and model not in (None, model_type):
        raise ValueError(f"run {run_name!r} uses model {model_type!r}; use a new run name for {model!r}")
    request = {"dataset": dataset, "subset_size": subset_size, "aromatic": aromatic,
               "diffusion_steps": diffusion_steps, "transition": transition, "optimizer": optimizer,
               "weight_decay": weight_decay}
    settings = resolve_settings(request, ckpt, model_type)
    cfg = _fill_defaults(cfg, model_type, settings["dataset"])
    if isinstance(features, dict):
        features = FeatureConfig.from_dict(features)
    conflict = features_conflict(ckpt, features)
    if conflict:
        raise ValueError(f"run {run_name!r} uses extra features {conflict[0]}, not the requested {conflict[1]}; "
                         "use a new run name")
    run = build_run(ckpt, cfg.lr, settings, model_type, hidden_dim=hidden_dim, n_layers=n_layers, dropout=dropout,
                    features=features, n_heads=n_heads)
    if run.sampler is not None:
        position = f", {run.sampler.position}/{len(run.data.train_idx)} molecules into the next" \
            if run.sampler.position and not run.sampler.epoch_done else ""
        print(f"resuming {run_name} after epoch {run.start_epoch}/{cfg.epochs}{position}", flush=True)

    logger = RunLogger(run_dir, run.start_epoch, val_ts(run.T), run.info)
    logger.load_window_state(ckpt.get("logger_window") if ckpt is not None else None)
    logger.write_config(run_description(run, run_name, cfg))
    finished = train(run, run_dir, logger, cfg)
    return run, run_dir, finished
