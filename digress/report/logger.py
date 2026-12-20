"""
changes: logs relaxed validity, uses a run's info.
"""

import csv
import json
import re
import time

import torch

from digress.report.runinfo import run_info

SAMPLE_FIELDS = [
    "epoch",
    "valid_connected",
    "validity",
    "connected",
    "uniqueness",
    "novelty",
    "vun",
    "fail_valence",
    "relaxed_validity",
    "fail_other",
    "bonds_per_mol",
    "tv_n_atoms",
    "tv_atom_types",
    "tv_bond_types",
    "tv_valence",
]

# loss names written before the _ce / _nll suffixes existed: train_loss, val_atom, val_t100, test_bond, ... (for
# supporting prior runs)
_OLD_CE_NAME = re.compile(r"^(?:(?:train|train_eval|val|test)_(?:loss|atom|bond)|(?:val|test)_t\d+)$")

def renamed_old_columns(row):
    """Row or test_results dict with the CE names of older versions renamed to their _ce names."""
    return {(f"{k}_ce" if _OLD_CE_NAME.match(k) else k): v for k, v in row.items()}

NLL_COLUMNS = ("nll", "X_kl_nll", "E_kl_nll", "X_logp_nll", "E_logp_nll", "log_pN_nll", "kl_prior_nll")

def class_ce_columns(info):
    """train_atom_ce_<element> and train_bond_ce_<bond type> (none, single, ...): authors' reference implementations
    per-class training CE (a binary CE per class, DiGress-fixed_bug/src/metrics/molecular_metrics_discrete.py),
    averaged over all real atoms / atom pairs of the epoch. No columns without a DatasetInfo"""
    if info is None:
        return []
    return [f"train_atom_ce_{a}" for a in info.atom_list] + [f"train_bond_ce_{b}" for b in info.bond_labels]

def metric_fields(val_ts, info=None):
    """One row per epoch.
     The validation columns are empty on epochs without validation. Loss columns end in _ce
    (training loss: cross-entropy of the clean-graph prediction, bonds weighted) or _nll , the variational bound on
    -log p(G), nat. units (nats) per molecule, as in the reference's val/epoch_NLL; refer digress.training.nll)
    val_full: 1 = whole val split (those epochs rank the checkpoints), 0 = the fixed val subset."""
    return [
        "epoch",
        "train_loss_ce",
        "train_atom_ce",
        "train_bond_ce",
        *class_ce_columns(info),
        # train_eval pass switched off (digress.training.loop):
        # "train_eval_loss_ce", "train_eval_atom_ce", "train_eval_bond_ce",
        "val_loss_ce",
        "val_atom_ce",
        "val_bond_ce",
        *(f"val_t{t}_ce" for t in val_ts),
        *(f"val_{c}" for c in NLL_COLUMNS),
        "val_full",
        "grad_norm",
        "lr",
        "steps_per_sec",
        "gpu_mem_gb",
        "elapsed_min",
    ]


class CsvLog:

    def __init__(self, path, fields, keep_until_epoch):
        self.path, self.fields = path, fields
        rows = []
        if path.exists():
            with open(path) as f:
                rows = [  # rows without an epoch are dropped
                    renamed_old_columns(r) for r in csv.DictReader(f)
                    if r.get("epoch") and int(r["epoch"]) <= keep_until_epoch
                ]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def write(self, row):
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, self.fields, extrasaction="ignore").writerow(
                {k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()}
            )


class RunLogger:

    def __init__(self, run_dir, start_epoch, val_ts, info=None):
        self.run_dir, self.info = run_dir, info
        (run_dir / "samples").mkdir(parents=True, exist_ok=True)
        self.metrics = CsvLog(
            run_dir / "metrics.csv", metric_fields(val_ts, info), start_epoch
        )
        self.samples = CsvLog(run_dir / "samples.csv", SAMPLE_FIELDS, start_epoch)
        self.t0 = time.time()
        self._reset_window()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _reset_window(self):
        # running totals of the current epoch: (loss, atom_loss, bond_loss, grad_norm) summed over the steps, then (with
        # a DatasetInfo) the per-class CE sums of the atom types and bond types and the number of atoms and atom pairs
        # (training.loss.per_class_ce_sums); plus seconds and steps
        n_class = len(class_ce_columns(self.info))
        self.sums, self.train_time, self.steps = torch.zeros(4 + (n_class + 2 if n_class else 0)), 0.0, 0

    def window_state(self):
        return {"sums": self.sums.tolist(), "train_time": self.train_time, "steps": self.steps}

    def load_window_state(self, state):
        if state:
            sums = torch.tensor(state["sums"])
            if len(sums) != len(self.sums):
                sums = torch.cat([sums[:4], torch.zeros(len(self.sums) - 4)])
            self.sums, self.train_time, self.steps = sums, state["train_time"], state["steps"]

    def write_config(self, settings):
        text = json.dumps({**settings, **run_info()}, indent=2, default=str) + "\n"
        (self.run_dir / "config.json").write_text(text)

    def add_train_step(self, stats, seconds):
        self.sums += stats
        self.train_time += seconds
        self.steps += 1

    def log_epoch(self, epoch, num_epochs, lr, val=None):
        """Writes the metrics row of a finished epoch: running train loss over the epoch, plus on validation epochs the
        dict of training.nll.split_vlb (val_*_ce, val_nll, val_*_nll, val_t*_ce) with val_full; None otherwise."""
        train_loss, train_atom, train_bond, grad = (self.sums[:4] / self.steps).tolist()
        row = {
            "epoch": epoch,
            "train_loss_ce": train_loss,
            "train_atom_ce": train_atom,
            "train_bond_ce": train_bond,
            "grad_norm": grad,
            "lr": lr,
            "steps_per_sec": self.steps / max(self.train_time, 1e-9),
            "gpu_mem_gb": (
                torch.cuda.max_memory_allocated() / 1e9
                if torch.cuda.is_available()
                else 0.0
            ),
            "elapsed_min": (time.time() - self.t0) / 60,
        }
        if len(self.sums) > 4:  # per-class CE: sum over all atoms / atom pairs of the epoch, as the reference
            n_atoms, n_edges = self.sums[-2:].clamp(min=1).tolist()
            per_class = self.sums[4:-2].tolist()
            n_types = self.info.num_atom_types
            row.update({f"train_atom_ce_{a}": s / n_atoms for a, s in zip(self.info.atom_list, per_class[:n_types])})
            row.update({f"train_bond_ce_{b}": s / n_edges for b, s in zip(self.info.bond_labels, per_class[n_types:])})
        line = f"epoch {epoch}/{num_epochs}  train CE {train_loss:.4f}  grad {grad:.2f}"
        if val is not None:
            row.update(val)
            line += (f"  |  val CE {val['val_loss_ce']:.4f}  |  val NLL {val['val_nll']:.2f}"
                     + ("" if val.get("val_full", 1) else " (val subset)"))
        self.metrics.write(row)
        print(line, flush=True)
        self._reset_window()

    def log_samples(self, epoch, scores, samples):
        try:
            from digress.report.molecules import show

            atoms, adj, mask = (x[:16] for x in samples)
            show(atoms, adj, mask, outfile=self.run_dir / "samples" / f"epoch_{epoch:04d}.png", info=self.info)
        except (RuntimeError, ImportError) as err:
            print(f"  could not draw samples: {err}", flush=True)
        self.samples.write({"epoch": epoch, **{k: scores[k] for k in SAMPLE_FIELDS[1:]}})
        print(
            f"  samples @ epoch {epoch}: valid+connected {scores['valid_connected']:.2f}  validity {scores['validity']:.2f}  "
            f"connected {scores['connected']:.2f}  relaxed {scores['relaxed_validity']:.2f}  vun {scores['vun']:.2f}  bonds/mol {scores['bonds_per_mol']:.1f}",
            flush=True,
        )

