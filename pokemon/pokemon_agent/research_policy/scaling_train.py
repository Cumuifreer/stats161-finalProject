"""Run the existing Battle trainer on a nested, card-pool-level data subset."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from ..draft_league import save
from ..research_learn80 import train


def subset(episodes, fraction, seed):
    pools = episodes // 4
    roots, inverse = np.unique(pools, return_inverse=True)
    order = sorted(roots, key=lambda root: sha256(f"scaling/{seed}/{int(root)}".encode()).digest())
    selected = set(order[:max(1, int(len(order) * fraction))])
    flags = np.asarray([root in selected for root in roots])
    return flags[inverse], sorted(int(root) for root in selected)


def run():
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--data-fraction", type=float, required=True)
    options.add_argument("--subset-seed", type=int, default=78222433)
    options.add_argument("--output", type=Path, required=True)
    args, remainder = options.parse_known_args()
    if not 0. < args.data_fraction <= 1.:
        options.error("Data fraction must be in (0, 1]")
    original = train.dataset
    sample = {}

    def dataset(sources, branches, catalog):
        if branches:
            raise ValueError("Use registered population directories for card-pool subsampling")
        (training, held), hashes, reports = original(sources, branches, catalog)
        mask, selected = subset(training["root"], args.data_fraction, args.subset_seed)
        sample.update({"fraction_requested": args.data_fraction, "subset_seed": args.subset_seed,
                       "pool_roots": selected, "all_training_positions": len(mask), "selected_positions": int(mask.sum()),
                       "held_positions": len(held["root"]), "training_source_sha256": hashes,
                       "subset_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})
        return [{key: rows[mask] for key, rows in training.items()}, held], hashes, reports

    sys.argv[1:] = [*remainder, "--output", str(args.output)]
    with patch.object(train, "dataset", dataset):
        train.main()
    save(args.output / "subset.json", sample)


if __name__ == "__main__":
    run()
