"""
new file cli/prepare_data.py

building the cache once so not required to rebuild each time
"""

import argparse
import os

from digress.data.dataset import cache_path, get_dataset, load_cache
from digress.data.info import DATASETS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="moses")
    parser.add_argument("--subset-size", type=int, help="QM9 (qm9/qm9h) only (MOSES subsets are always views of full cache)")
    parser.add_argument("--aromatic", action=argparse.BooleanOptionalAction, default=None,
                        help="aromatic bonds as a 5th edge class (default: on for moses, as the reference; off = kekulized for qm9 / qm9h); --no-aromatic kekulizes")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="RDKit worker processes")
    args = parser.parse_args()

    load_cache(args.dataset, args.subset_size, args.aromatic, workers=args.workers)
    data = get_dataset(args.dataset, args.subset_size, args.aromatic)
    print(f"{cache_path(args.dataset, args.subset_size, args.aromatic)}: {len(data)} molecules "
          f"(train {len(data.train_idx)}, val {len(data.val_idx)}, test {len(data.test_idx)}), "
          f"max {data.info.max_atoms} atoms, skipped {data.meta['skipped']}, "
          f"{data.meta['invalid_graphs']} graphs rejected by RDKit (kept)")


if __name__ == "__main__":
    main()
