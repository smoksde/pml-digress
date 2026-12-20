"""
changes: TrainConfig collect atgs which may change betweens resuming runs
(steps, lr, val_size, max minutes)

val_ts(T) replaces VAL_TS
--max-minutes saves last.pt with some time left so it should not break anything
if the job is terminated.

setup_run() functionality moved to training/api.py
"""
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from digress.config import (
    BATCH_SIZE,
    CHECKPOINT_INTERVAL,
    CHECKPOINT_TOP_K,
    DEVICE,
    EDGE_LOSS_WEIGHT,
    GRAD_CLIP,
    LEARNING_RATE,
    RANDOM_SEED,
    REFERENCE_SIZE,
    VAL_BY_T,
    VAL_T_FRACTIONS,
)
from digress.data.dataset import EpochSampler, subsample
from digress.data.graphs import edge_vector_to_adj
from digress.diffusion.sampling import generate
from digress.evaluation.metrics import distribution_distances, evaluate, graph_histograms
from digress.models.conditioning import normalize
from digress.training.checkpoint import save_checkpoint
from digress.training.loss import compute_loss, per_class_ce_sums, predict
from digress.training.nll import split_vlb

EPOCH_CKPT = re.compile(r"epoch_(\d+)\.pt$")

@dataclass
class TrainConfig:
    """Args of a training call which are not part of the run itself (i.e. may change between runs)"""

    epochs: int = None
    batch_size: int = BATCH_SIZE
    lr: float = LEARNING_RATE
    seed: int = RANDOM_SEED
    edge_loss_weight: float = EDGE_LOSS_WEIGHT
    grad_clip: float = GRAD_CLIP
    val_interval: int = None  # validation (CE + NLL), full validations rank the top-k checkpoints
    sample_interval: int = None  # sample quality, sampling epochs always validate on the whole split
    val_by_t: bool = VAL_BY_T  # also the val CE at each fixed t of val_ts(T)
    checkpoint_interval: int = CHECKPOINT_INTERVAL  # last.pt
    eval_samples: int = None
    val_size: int = None  # cap on val molecules on non-sampling epochs, None or 0 = the whole val split
    max_minutes: float = None  # stop cleanly (saving last.pt, mid-epoch) after this much wall time
    ema_decay: float = 0.0  # placeholder, not yet added.

    def __post_init__(self):
        if self.ema_decay:
            raise NotImplementedError("EMA of the weights planned but not implemented yet; use --ema-decay 0 or omit")


def val_ts(T, fractions=VAL_T_FRACTIONS):
    return [max(1, round(f * T)) for f in fractions]


def train_step(run, batch_size, edge_weight, grad_clip):
    batch = run.data.batch(run.sampler.next(batch_size))
    n = batch[0].shape[0]  # the last batch of an epoch can be smaller
    t = torch.randint(1, run.T + 1, (n,), device=DEVICE)
    prediction = predict(run, batch, t)
    loss, atom_loss, bond_loss = compute_loss(*prediction, edge_weight)  # as denoise_loss
    run.opt.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(run.model.parameters(), grad_clip or float("inf"))
    run.opt.step()
    # [loss, atom CE, bond CE, grad norm, per-class CE sums + counts (training.loss.per_class_ce_sums)]
    head = torch.stack([loss.detach(), atom_loss.detach(), bond_loss.detach(), grad_norm.detach()]).float()
    return torch.cat([head, per_class_ce_sums(*prediction).float()]).cpu()


@contextmanager
def _evaluating(model):
    # removed re-seeding, now drawing each time new same as reference.
    was_training = model.training
    model.eval()
    with torch.no_grad():
        yield
    model.train(was_training)

def reference_histograms(data, idx, cap=REFERENCE_SIZE):
    return graph_histograms(*data.graphs(subsample(idx, cap)), info=data.info)


def sample_conditions(run, n):
    if not run.model.y_dim:
        return None
    data = run.data
    idx = data.train_idx[torch.randint(len(data.train_idx), (n,))]
    return normalize(data.y[idx], data.y_mean, data.y_std).to(DEVICE)


def sample_quality(run, n, ref_idx=None):
    data = run.data
    ref_idx = data.val_idx if ref_idx is None else ref_idx
    with _evaluating(run.model):
        atoms, bonds, mask, _ = generate(run.model, run.atom_diffusion, run.bond_diffusion,
                                         run.marginals["atom_count_dist"], n, run.info, sample_conditions(run, n))
    adj = edge_vector_to_adj(bonds, run.info.max_atoms)
    scores = evaluate(atoms.cpu(), adj.cpu(), mask.cpu(), data.train_smiles_flat, run.info)
    scores.update(distribution_distances(graph_histograms(atoms, adj, mask, run.info),
                                         reference_histograms(data, ref_idx)))
    return scores, (atoms.cpu(), adj.cpu(), mask.cpu())


def is_due(epoch, interval, num_epochs):
    return epoch % interval == 0 or epoch == num_epochs

def epoch_checkpoint(ckpt_dir, epoch):
    return ckpt_dir / f"epoch_{epoch:04d}.pt"


def update_top_k(run, ckpt_dir, epoch, val_nll, k=None):
    """Same as PyTorch Lightning ModelCheckpoint(monitor=val NLL, mode="min", save_top_k=k): keep the k epochs with the
    lowest val NLL as epoch_XXXX.pt. A new epoch enters if fewer than k are kept or is strictly better than the
    worst one, which is then deleted."""
    k = CHECKPOINT_TOP_K if k is None else k
    if len(run.top_k) >= k and not val_nll < max(run.top_k)[0]:
        return
    run.top_k.append((val_nll, epoch))
    run.top_k.sort()
    evicted = run.top_k[k:]
    run.top_k = run.top_k[:k]
    save_checkpoint(epoch_checkpoint(ckpt_dir, epoch), run, epoch)
    for _, old_epoch in evicted:
        epoch_checkpoint(ckpt_dir, old_epoch).unlink(missing_ok=True)


def remove_stale_epoch_checkpoints(ckpt_dir, completed_epochs):
    """epoch_XXXX.pt files after the epoch the run resumes from were written by an interrupted job after its last.pt;
    the resumed run redoes those epochs and does not know them"""
    for path in ckpt_dir.glob("epoch_*.pt"):
        match = EPOCH_CKPT.search(path.name)
        if match and int(match.group(1)) > completed_epochs:
            path.unlink()


def prune_top_k(run, ckpt_dir):
    """Before (re)starting, delete stale epoch files and forget ranked epochs whose file is gone. update_top_k deletes
    a removed file before last.pt is saved, so a job that dies in between resumes with a ranking that still lists it;
    left there, it would hold one of the top-k slots !"""
    remove_stale_epoch_checkpoints(ckpt_dir, run.sampler.completed_epochs)
    run.top_k = [entry for entry in run.top_k if epoch_checkpoint(ckpt_dir, entry[1]).exists()]


def train(run, run_dir, logger, cfg):
    """Trains until cfg.epochs epochs are complete or cfg.max_minutes ran out. Epochs are counted from 1.
    A run resumed from a mid-epoch checkpoint first finishes the epoch in the same batch order. Returns True if
    all epochs were done."""
    missing = [k for k in ("epochs", "val_interval", "sample_interval", "eval_samples") if getattr(cfg, k) is None]
    if missing:
        raise ValueError(f"TrainConfig needs {missing} (run_training fills them with the dataset defaults)")
    data = run.data
    ckpt_dir = run_dir / "checkpoints"
    val_subset = subsample(data.val_idx, cfg.val_size or None)  # fixed (seeded) subset for non-sampling epochs
    # train_eval pass (CE on a fixed train subset ) commented out, reference does not do it/ overfit
    # check from before, maybe remove later for readability/ to avoid confusion
    # train_eval_idx = subsample(data.train_idx, len(val_subset))
    if run.sampler is None:  # new run
        run.sampler = EpochSampler(data.train_idx, cfg.seed)
    prune_top_k(run, ckpt_dir)
    t_start = time.time()
    run.model.train()

    def out_of_time():
        return cfg.max_minutes is not None and (time.time() - t_start) / 60 > cfg.max_minutes

    def stop_message(where):
        print(f"stopping {where} after {cfg.max_minutes} min ({run.sampler.completed_epochs}/{cfg.epochs} epochs "
              "complete); resubmit to resume", flush=True)
        return False

    for epoch in range(run.sampler.completed_epochs + 1, cfg.epochs + 1):
        while True:  # the first next() of an epoch starts it.
            step_start = time.perf_counter()
            logger.add_train_step(train_step(run, cfg.batch_size, cfg.edge_loss_weight, cfg.grad_clip),
                                  time.perf_counter() - step_start)
            if run.sampler.epoch_done:
                break
            if out_of_time():  # mid-epoch: keep sampler position and epoch's running train loss
                save_checkpoint(ckpt_dir / "last.pt", run, run.sampler.completed_epochs, logger.window_state())
                return stop_message(f"during epoch {epoch}")
        assert run.sampler.completed_epochs == epoch, (run.sampler.state_dict(), epoch)

        sampling = is_due(epoch, cfg.sample_interval, cfg.epochs)
        val = None
        if is_due(epoch, cfg.val_interval, cfg.epochs):
            full = sampling or len(val_subset) == len(data.val_idx)
            val = split_vlb(run, cfg.edge_loss_weight, data.val_idx if full else val_subset, "val", by_t=cfg.val_by_t)
            val["val_full"] = int(full)
            # train_eval = split_vlb(run, cfg.edge_loss_weight, train_eval_idx, "train_eval", by_t=False)
            if full:
                run.last_full_val = (val["val_nll"], epoch)  # stored in the checkpoints saved from now on
        logger.log_epoch(epoch, cfg.epochs, run.opt.param_groups[0]["lr"], val)
        if val is not None and val["val_full"]:
            update_top_k(run, ckpt_dir, epoch, val["val_nll"])
        if sampling:
            logger.log_samples(epoch, *sample_quality(run, cfg.eval_samples))
        late = out_of_time()
        if is_due(epoch, cfg.checkpoint_interval, cfg.epochs) or late:
            save_checkpoint(ckpt_dir / "last.pt", run, epoch)
        if late and epoch < cfg.epochs:
            return stop_message(f"after epoch {epoch}")
    return run.sampler.completed_epochs >= cfg.epochs
