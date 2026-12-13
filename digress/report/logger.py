"""
changes: logs relaxed validity, uses a run's info.
"""

import csv
import json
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


def metric_fields(val_ts):
    """One row per epoch. Validation columns (train_eval_*, val_*) are empty on epochs without validation (val intervall)"""
    return [
        "epoch",
        "train_loss",
        "train_atom",
        "train_bond",
        "train_eval_loss",
        "train_eval_atom",
        "train_eval_bond",
        "val_loss",
        "val_atom",
        "val_bond",
        *(f"val_t{t}" for t in val_ts),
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
                rows = [  # rows without epoch are dropped
                    r for r in csv.DictReader(f) if r.get("epoch") and int(r["epoch"]) <= keep_until_epoch
                ]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)

    def write(self, row):
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, self.fields).writerow(
                {k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()}
            )


class RunLogger:

    def __init__(self, run_dir, start_epoch, val_ts, info=None):
        self.run_dir, self.info = run_dir, info
        (run_dir / "samples").mkdir(parents=True, exist_ok=True)
        self.metrics = CsvLog(
            run_dir / "metrics.csv", metric_fields(val_ts), start_epoch
        )
        self.samples = CsvLog(run_dir / "samples.csv", SAMPLE_FIELDS, start_epoch)
        self.t0 = time.time()
        self._reset_window()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _reset_window(self):
        # running totals of the current epoch: (loss, atom_loss, bond_loss, grad_norm), seconds, steps
        self.sums, self.train_time, self.steps = torch.zeros(4), 0.0, 0

    def window_state(self):
        return {"sums": self.sums.tolist(), "train_time": self.train_time, "steps": self.steps}

    def load_window_state(self, state):
        if state:
            self.sums, self.train_time, self.steps = torch.tensor(state["sums"]), state["train_time"], state["steps"]

    def write_config(self, settings):
        text = json.dumps({**settings, **run_info()}, indent=2, default=str) + "\n"
        (self.run_dir / "config.json").write_text(text)

    def add_train_step(self, stats, seconds):
        self.sums += stats
        self.train_time += seconds
        self.steps += 1

    def log_epoch(self, epoch, num_epochs, lr, val_losses=None, val_per_t=None, train_eval=None):
        train_loss, train_atom, train_bond, grad = (self.sums / self.steps).tolist()
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_atom": train_atom,
            "train_bond": train_bond,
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
        line = f"epoch {epoch}/{num_epochs}  train {train_loss:.4f}  grad {grad:.2f}"
        if val_losses is not None:
            row.update(dict(zip(("train_eval_loss", "train_eval_atom", "train_eval_bond"), train_eval)))
            row.update(dict(zip(("val_loss", "val_atom", "val_bond"), val_losses)))
            row.update(val_per_t)
            line += f"  train (fixed) {train_eval[0]:.4f}  val {val_losses[0]:.4f}"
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
