import os
from pathlib import Path

import torch

# Environment overrides
_ROOT = Path(__file__).resolve().parent.parent
# raw QM9 (PyG), only read to build the cache
DATA_DIR = Path(os.environ.get("DATASETS_DATASET_DIR", _ROOT / "qm9_pyg")).expanduser()
# MOSES csv files (train.csv, test.csv, test_scaffolds.csv); downloaded here if missing
MOSES_DIR = Path(os.environ.get("MOSES_DIR", _ROOT / "moses")).expanduser()
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", _ROOT / "outputs")).expanduser()
# QM9 target to condition on, e.g. "gap"; unset = unconditional (conditional generation left out for now)
LABEL_PROPERTY = os.environ.get("LABEL_PROPERTY") or None
# worker processes used when building a dataset cache (RDKit parsing of ~1.9M MOSES SMILES)
DATA_WORKERS = int(os.environ.get("DATA_WORKERS", "1"))

# Paths
CACHE_DIR = OUTPUT_DIR / "cache"
RUNS_DIR = OUTPUT_DIR / "runs"
BASELINES_DIR = OUTPUT_DIR / "baselines"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 0

# Data
DATASET = "qm9"
MAX_ATOMS = 9  # QM9 only; other datasets take it from their DatasetInfo
NUM_EDGES = MAX_ATOMS * (MAX_ATOMS - 1) // 2
QM9_SUBSET_SIZE = 50_000  # the Milestone 1 subset (--subset-size 50000); M2 default is the full dataset

#changing for M2, more similar to authors' code to make results more comparable, less restrictive filtering comp. to Milestone-1

#TRAIN_FRACTION = 0.9  # QM9: the rest is the test set, only for final evaluation
#VAL_FRACTION = 0.1  # QM9: share of the train part held out for validation / checkpoint selection
# QM9: the rest (0.1) is the test set, only for final evaluation

# QM9 split as the reference impl. does: all ~133k rows of gdb9.sdf.csv are
# shuffled and divided into QM9_TRAIN_SIZE train rows, int(QM9_TEST_FRACTION * rows) test rows and the rest validation
# (100,000 / 20,497 / 13,388); only then are the uncharacterized molecules dropped from each split
QM9_TRAIN_SIZE = 100_000
QM9_TEST_FRACTION = 0.1
# -- Rest is reserved as validation split

#changing M2 - more similar to authors' code to make results more comparable (preprocessing less restrictive)


#MARGINAL_SAMPLE_SIZE = 2_000  # train molecules used to estimate the noise marginals
# Train molecules used to estimate the noise marginals. None = all, as the reference impl. does, which loops over the
# whole train dataloader in node_types / edge_counts / node_counts, it also take val. samples for this, we only train samples
MARGINAL_SAMPLE_SIZE = None

QM9_TARGETS = {  # column in the PyG QM9 `y` tensor
    "mu": 0,
    "alpha": 1,
    "homo": 2,
    "lumo": 3,
    "gap": 4,
    "r2": 5,
    "zpve": 6,
    "u0": 7,
    "u": 8,
    "h": 9,
    "g": 10,
    "cv": 11,
}

# Diffusion
DIFFUSION_STEPS = 500  # DiGress paper default
LEGACY_DIFFUSION_STEPS = 200  # M1 checkpoints trained with this
TRANSITION = "marginal"
COSINE_SCHEDULE_OFFSET = 0.008

# Models
DEFAULT_MODEL = "digress"
M1_MODEL_PARAMS = {"hidden_dim": 256, "time_dim": 64}  # mlp / equivariant_mlp / simple_graph_transformer
# Graph Transformer sizes from DiGress authors (see their model/discrete.yaml, experiment/qm9_no_h.yaml, experiment/moses.yaml)
DIGRESS_PRESETS = {
    "qm9": {
        "n_layers": 9,
        "hidden_mlp_dims": {"X": 256, "E": 128, "y": 128},
        "hidden_dims": {"dx": 256, "de": 64, "dy": 64, "n_head": 8, "dim_ffX": 256, "dim_ffE": 128, "dim_ffy": 128},
        "dropout": 0.1,
    },
    "qm9h": {   #qm9h_with_h.yaml condig from DiGress authors' reference: 7 layers,
        "n_layers": 7,
        "hidden_mlp_dims": {"X": 256, "E": 128, "y": 128},
        "hidden_dims": {"dx": 256, "de": 64, "dy": 64, "n_head": 8, "dim_ffX": 256, "dim_ffE": 128, "dim_ffy": 128},
        "dropout": 0.1,
    },
    "moses": {
        "n_layers": 12,
        "hidden_mlp_dims": {"X": 256, "E": 128, "y": 256},
        "hidden_dims": {"dx": 256, "de": 64, "dy": 128, "n_head": 8, "dim_ffX": 256, "dim_ffE": 128, "dim_ffy": 256},
        "dropout": 0.1,
    },
}

# Training (switched to epochs from steps)
TRAIN_EPOCHS = 100  # M1 models: 100 epochs default
BATCH_SIZE = 256  # 256 for M1 models
LEARNING_RATE = 1e-3  # M1 models (using Adam)
# defaults for the DiGress model when --lr / --batch-size are not given (DiGress authors uses AdamW and lr 2e-4), epochs
# like in the reference implementation
DIGRESS_TRAIN_PRESETS = {"qm9": {"lr": 2e-4, "batch_size": 1024, "epochs": 1000},
                         "qm9h": {"lr": 2e-4, "batch_size": 512, "epochs": 2000},
                         "moses": {"lr": 2e-4, "batch_size": 256, "epochs": 300}}
WEIGHT_DECAY = 1e-12  # DiGress authors AdamW default
EDGE_LOSS_WEIGHT = 5.0  # DiGress paper
GRAD_CLIP = None # reference not clipping

# Validation schedule, as the reference: it validates every 5 epochs on QM9 (general.check_val_every_n_epochs in
# general_default.yaml) and every epoch on MOSES, and samples every 4th
# validation.
VAL_INTERVAL = {"qm9": 5, "qm9h": 5, "moses": 1}  # epochs between validation passes (val CE, val NLL, top-k ranking)
SAMPLE_INTERVAL = {"qm9": 20, "qm9h": 20, "moses": 4}  # epochs between sample-quality evaluations
# the val CE at the fixed t of VAL_T_FRACTIONS during training: one extra forward pass over the val split per t.
# Off by default (the reference has no such pass), the test evaluation also per default does not have it.
VAL_BY_T = False
CHECKPOINT_INTERVAL = 1  # epochs between last.pt saves; --max-minutes also saves mid-epoch
# molecules sampled at each sample quality evaluation during training (reference: general.samples_to_generate)
EVAL_SAMPLES = {"qm9": 512, "qm9h": 512, "moses": 256}
# the val CE is also reported at these fractions of T: t = max(1, round(f * T)) -> 1, 100, ..., 500 for T = 500
VAL_T_FRACTIONS = (0, 0.2, 0.4, 0.6, 0.8, 1.0)
# cap on validation molecules on epochs without! sampling (just a fixed seeded subset of the val split). Sampling epochs
# and the last epoch always validate on the whole split. Only those rank checkpoints.
# None = always the whole split
# (QM9: ~20k molecules; MOSES: ~176k test.csv molecules (val split), the 20k subset for non-sampling epochs to make faster)
VAL_SIZE = {"qm9": None, "qm9h": None, "moses": 20_000}
CHECKPOINT_TOP_K = 5  # epoch checkpoints kept, ranked by val NLL (reference: ModelCheckpoint save_top_k=5)


TEST_EVAL_SIZE = None  # cap on test molecules for test loss / denoising metrics at the end, using None-> entire test split
# graphs per batch of the val / test CE and NLL passes (digress.training.nll.split_vlb): the reference's val and test
# loaders use train.batch_size of the experiment config (qm9_no_h 1024, qm9_with_h 512, moses 256), whatever model is
# evaluated
LOSS_EVAL_BATCH_SIZE = {name: preset["batch_size"] for name, preset in DIGRESS_TRAIN_PRESETS.items()}
REFERENCE_SIZE = None  # cap on reference molecules (real molecules, so test split molecules) for histogram TVs and (SNN/Frag/Scaf --> molesets? maybe later)
# during a sampling-epoch, using None --> using entire test split

# Sampling
NUM_SAMPLES = 100
SAMPLE_BATCH_SIZE = 512  # graphs denoised in parallel
FINAL_SAMPLES = {"qm9": 10_000, "qm9h": 10_000, "moses": 25_000}  # paper's evaluation sample sizes

# Valence-heuristic baseline
HEURISTIC_P_UPGRADE = 0.3
HEURISTIC_P_RING = 0.3
