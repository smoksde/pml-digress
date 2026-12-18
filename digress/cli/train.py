import argparse

from digress.config import (
    CHECKPOINT_INTERVAL,
    CHECKPOINT_TOP_K,
    EDGE_LOSS_WEIGHT,
    EVAL_SAMPLES,
    GRAD_CLIP,
    RANDOM_SEED,
    SAMPLE_INTERVAL,
    VAL_BY_T,
    VAL_INTERVAL,
    VAL_SIZE,
)
from digress.data.info import DATASETS
from digress.diffusion.discrete import TRANSITIONS
from digress.features import STRUCTURAL, FeatureConfig
from digress.models.registry import MODEL_REGISTRY
from digress.training.api import run_training
from digress.training.loop import TrainConfig


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train (or resume) a denoising diffusion model. Run settings default to the checkpoint's values "
                    "when resuming; model settings only apply to new runs.")
    parser.add_argument("--run-name", required=True, help="folder under outputs/runs/; reuse it to resume")

    run = parser.add_argument_group("run settings (fixed once a run exists)")
    run.add_argument("--dataset", choices=sorted(DATASETS),
                     help="default: qm9 (heavy atoms only); qm9h: QM9 with explicit hydrogens")
    run.add_argument("--subset-size", type=int,
                     help="qm9 / qm9h: first N molecules of the seeded shuffle; MOSES: N train molecules")
    run.add_argument("--aromatic", action=argparse.BooleanOptionalAction, default=None,
                     help="aromatic bonds as a 5th edge class (default: on for moses, as the reference; off = kekulized for qm9 / qm9h); --no-aromatic kekulizes")
    run.add_argument("--diffusion-steps", type=int, help="T (default 500)")
    run.add_argument("--transition", choices=TRANSITIONS, help="noise limit distribution (default: marginal)")
    run.add_argument("--optimizer", choices=("adam", "adamw"), help="default: adamw for digress, adam otherwise")
    run.add_argument("--weight-decay", type=float)

    model = parser.add_argument_group("model (new runs only)")
    model.add_argument("--model", choices=sorted(MODEL_REGISTRY), help="default: digress")
    model.add_argument("--hidden-dim", type=int, help="width (digress: sets dx and dim_ffX; must be divisible by "
                                                      "--n-heads)")
    model.add_argument("--n-layers", type=int, help="digress / simple_graph_transformer depth")
    model.add_argument("--n-heads", type=int, help="digress only: attention heads (default 8; must divide dx)")
    model.add_argument("--dropout", type=float, help="digress only (default 0.1)")
    model.add_argument("--extra-features", choices=STRUCTURAL, default="none",
                       help="structural/spectral features of the noisy graph, recomputed at every step (default: none; "
                            "DiGress reference setup: --extra-features all --molecular-features)")
    model.add_argument("--molecular-features", action="store_true",
                       help="charge/valency/molecular-weight features of the noisy graph (as in the reference code)")
    model.add_argument("--node-index-features", action="store_true",
                       help="one-hot node position; breaks permutation equivariance (ablation)")

    tr = parser.add_argument_group("training (intervals count epochs)")
    tr.add_argument("--epochs", type=int,
                    help="total epochs of the run; a resumed run trains until this many epochs are complete "
                         "(default: digress 1000 (qm9) / 2000 (qm9h) / 300 (moses) as in the reference, 100 (M1))")
    tr.add_argument("--lr", type=float, help="default: 2e-4 for digress, 1e-3 otherwise")
    tr.add_argument("--batch-size", type=int,
                    help="default: digress 1024 (qm9) / 512 (qm9h) / 256 (moses) as in the reference; 256 (M1)")
    tr.add_argument("--seed", type=int, default=RANDOM_SEED)
    tr.add_argument("--edge-loss-weight", type=float, default=EDGE_LOSS_WEIGHT)
    tr.add_argument("--grad-clip", type=float, default=GRAD_CLIP,
                    help="max gradient norm; default / 0: off, as in the reference")
    tr.add_argument("--val-interval", type=int,
                    help="epochs between validation passes (val CE and val NLL; default per dataset as the reference: "
                         + ", ".join(f"{k} {v}" for k, v in VAL_INTERVAL.items())
                         + f"). Validations on the whole val split rank the {CHECKPOINT_TOP_K} epoch_XXXX.pt "
                           "checkpoints by val NLL")
    tr.add_argument("--val-by-t", action=argparse.BooleanOptionalAction, default=VAL_BY_T,
                    help="also report the val CE at fixed t = 1, 100, ..., T on every validation (one extra forward "
                         "pass over the val split per t; default off, as the reference)")
    tr.add_argument("--sample-interval", type=int,
                    help="epochs between sample-quality evaluations (default per dataset: "
                         + ", ".join(f"{k} {v}" for k, v in SAMPLE_INTERVAL.items()) + ")")
    tr.add_argument("--checkpoint-interval", type=int, default=CHECKPOINT_INTERVAL,
                    help=f"epochs between last.pt saves (default {CHECKPOINT_INTERVAL})")
    tr.add_argument("--eval-samples", type=int,
                    help="molecules per sample-quality evaluation (default as the reference's samples_to_generate: "
                         + ", ".join(f"{k} {v}" for k, v in EVAL_SAMPLES.items()) + ")")
    tr.add_argument("--val-size", type=int,
                    help="cap on val molecules (a fixed seeded subset) on epochs without sampling; sampling epochs and "
                         "the last epoch always use the whole split; 0 = always the whole split (default per dataset: "
                         + ", ".join(f"{k} {v or 'whole split'}" for k, v in VAL_SIZE.items()) + ")")
    tr.add_argument("--max-minutes", type=float,
                    help="save last.pt (also mid-epoch) and exit after this wall time (SLURM limit)")
    tr.add_argument("--ema-decay", type=float, default=0.0, help="reserved; EMA is not implemented yet")
    return parser


def main():
    args = build_parser().parse_args()
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                      edge_loss_weight=args.edge_loss_weight, grad_clip=args.grad_clip,
                      val_interval=args.val_interval, sample_interval=args.sample_interval, val_by_t=args.val_by_t,
                      checkpoint_interval=args.checkpoint_interval, eval_samples=args.eval_samples,
                      val_size=args.val_size, max_minutes=args.max_minutes, ema_decay=args.ema_decay)
    features = FeatureConfig(args.extra_features, args.molecular_features, args.node_index_features)
    run_training(args.run_name, cfg, model=args.model, dataset=args.dataset, subset_size=args.subset_size,
                 aromatic=args.aromatic, diffusion_steps=args.diffusion_steps, transition=args.transition,
                 optimizer=args.optimizer, weight_decay=args.weight_decay, hidden_dim=args.hidden_dim,
                 n_layers=args.n_layers, dropout=args.dropout, features=features, n_heads=args.n_heads)


if __name__ == "__main__":
    main()
