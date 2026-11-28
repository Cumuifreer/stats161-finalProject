"""Compare two Preview models on the registered internal validation pools."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..battle_league import configure_torch
from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..research_learn80.preview_outcome import PreviewOutcome
from ..research_learn80.preview_population import SHAPE, group, run


@torch.inference_mode()
def choices(checkpoint, data, catalog):
    config = read(checkpoint / "config.json")
    if config["catalog"] != catalog:
        raise ValueError("Preview validation card catalog differs")
    model = PreviewOutcome(**config["network"]).eval()
    model.load_state_dict(torch.load(checkpoint / "state_dict.pt", map_location="cpu", weights_only=True))
    batches = torch.arange(len(data[0])).split(64)
    estimates, labels = zip(*run(model, data, batches), strict=True)
    logits, outcomes = torch.cat(estimates), torch.cat(labels)
    win = logits.sigmoid()
    rank = .85 * win.mean(dim=2) + .15 * win.min(dim=2).values
    return rank.argmax(1).numpy(), float(F.binary_cross_entropy_with_logits(logits, outcomes))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "control", "candidate", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a fresh output path")
    configure_torch()
    paths = sorted(args.data.glob("*.npz"))
    manifest = read(args.data / "pools.json")
    _, validation = group(paths, args.data, torch.device("cpu"))
    raw, roots = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as rows:
            pool = rows["root"]
            held = [int(manifest["pools"][str(root)][:8], 16) % 8 == 0 for root in pool]
            raw.append(rows["continuation_labels"][held])
            roots.extend(pool[held][::SHAPE[0] * SHAPE[1]].tolist())
    styles = manifest["continuations"]
    values = np.concatenate(raw).reshape(-1, *SHAPE, len(styles)).mean(axis=2)
    baseline, nll0 = choices(args.control, validation, manifest["catalog"])
    candidate, nll1 = choices(args.candidate, validation, manifest["catalog"])
    if len(set(roots)) != len(values) or len(baseline) != len(values):
        raise ValueError("Internal validation is expected to have one matrix per pool")
    indices = np.arange(len(values))
    a, b = values[indices, baseline], values[indices, candidate]
    delta = b - a
    pairs = {"control": float(a.mean()), "candidate": float(b.mean()), "delta": float(delta.mean()),
             "pool_ci95": mean_ci(delta.mean(1).tolist())}
    families = [{"style": style, "delta": float(gains.mean()), "pool_ci95": mean_ci(gains.tolist())}
                for style, gains in zip(styles, delta.T, strict=True)]
    save(args.output, {"stage": "internal validation also used for epoch selection", "pools": len(roots),
         "parent_nll": nll0, "candidate_nll": nll1, "different_choices": int((baseline != candidate).sum()),
         "paired": pairs, "families": families,
         "sha256": {str(path): sha256(path.read_bytes()).hexdigest() for path in
                    (args.data / "pools.json", args.control / "state_dict.pt", args.candidate / "state_dict.pt")}})
    print(pairs, families, flush=True)


if __name__ == "__main__":
    main()
