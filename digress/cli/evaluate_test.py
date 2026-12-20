"""
changes/ see cli/commmon.py:; also for cli/sample.py, cli/evaluate_baseline.py cli/export_smiles.py
"""

import argparse
import json
from pathlib import Path

from digress.config import EDGE_LOSS_WEIGHT, REFERENCE_SIZE, TEST_EVAL_SIZE, VAL_BY_T
from digress.evaluation.denoising import denoising_table
from digress.evaluation.test import evaluate_run, save_samples
from digress.report.tables import format_table
from digress.training.checkpoint import load_run
from digress.training.nll import NLL_PARTS


def _edge_weight(run_dir, override):
    if override is not None:
        return override
    config = run_dir / "config.json"
    if config.exists():
        return json.loads(config.read_text()).get("edge_loss_weight", EDGE_LOSS_WEIGHT)
    return EDGE_LOSS_WEIGHT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path,
                        help="e.g. outputs/runs/my_run/checkpoints/last.pt (final weights, as the reference tests "
                             "after training) or one of the top-5 val-NLL checkpoints epoch_XXXX.pt")
    parser.add_argument("-n", type=int,
                        help="molecules to sample for sample quality (default: 10000 QM9 / 25000 MOSES, as the paper)")
    parser.add_argument("--max-test", type=int, default=TEST_EVAL_SIZE,
                        help="cap on test molecules for test CE / NLL / denoising metrics (default: the whole test split)")
    parser.add_argument("--reference-size", type=int, default=REFERENCE_SIZE,
                        help="test molecules used as reference for SNN / Frag / Scaf / FCD")
    parser.add_argument("--by-t", action=argparse.BooleanOptionalAction, default=VAL_BY_T,
                        help="also report the test CE at fixed t = 1, 100, ..., T (one extra forward pass over the test "
                             "split per t; feeds the test-loss-by-t figure; default off)")
    parser.add_argument("--no-distribution", action="store_true", help="skip SNN / Frag / Scaf / FCD / Filters")
    parser.add_argument("--edge-loss-weight", type=float, help="default: the value from the run's config.json")
    parser.add_argument("--out", type=Path, help="default: test_results.json in the run folder")
    args = parser.parse_args()

    ckpt, run = load_run(args.checkpoint)
    run_dir = args.checkpoint.resolve().parent.parent
    edge_weight = _edge_weight(run_dir, args.edge_loss_weight)
    results, (atoms, adj, mask), smiles = evaluate_run(run, edge_weight, args.n, args.max_test,
                                                       not args.no_distribution, args.reference_size, args.by_t)
    # epoch-based checkpoints store completed epochs; those of the former step-based loop only their step
    position = {"epoch": ckpt["epoch"]} if "epoch" in ckpt else {"step": ckpt.get("step")}
    # val NLL of the checkpoint's last full validation (None for checkpoints ranked by val CE or saved before one)
    results = {"checkpoint": str(args.checkpoint), **position, "val_nll": ckpt.get("val_nll"),
               "val_nll_epoch": ckpt.get("val_nll_epoch"), **results}

    where = " ".join(f"{k} {v}" for k, v in position.items())
    val = "" if results["val_nll"] is None else \
        f"  |  val NLL {results['val_nll']:.2f} (epoch {results['val_nll_epoch']})"
    print(f"checkpoint {where}{val}  |  {results['n_test_evaluated']} test molecules")
    print(f"  test CE  {results['test_loss_ce']:.4f} (atom {results['test_atom_ce']:.4f}, "
          f"bond {results['test_bond_ce']:.4f})")
    print(f"  test NLL {results['test_nll']:.2f} nats/molecule ("
          + ", ".join(f"{part} {results[f'test_{part}_nll']:.2f}" for part in NLL_PARTS) + ")")
    by_t = {k: v for k, v in results.items() if k.startswith("test_t")}
    if by_t:
        print("test CE by t: " + "  ".join(f"{k.removeprefix('test_').removesuffix('_ce')} {v:.3f}"
                                           for k, v in by_t.items()))
    print("samples: " + "  ".join(f"{k} {v:.3f}" for k, v in results["samples"].items() if k != "n"))
    if "distribution" in results:
        print("distribution: " + "  ".join(f"{k} {'-' if v is None else f'{v:.3f}'}"
                                           for k, v in results["distribution"].items()))
    print("\n".join(format_table(denoising_table(results["denoising"], run.info.bond_labels))))

    out = args.out or run_dir / "test_results.json"
    out.write_text(json.dumps(results, indent=2))
    save_samples(out.with_name("test_samples.pt"), atoms, adj, mask, smiles)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

