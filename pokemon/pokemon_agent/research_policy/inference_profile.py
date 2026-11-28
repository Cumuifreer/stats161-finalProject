"""Measure batch-one Battle forward passes on real public positions."""

import argparse
from hashlib import sha256
from os import getenv
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from ..battle_league import configure_torch, load_model, make_batch
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from .search_selfplay import FIELDS


DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


@torch.inference_mode()
def profile(checkpoint, cards, positions, device, steps, warmup, precision="float32", compare=False):
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device.type)
    started = perf_counter()
    dtype = DTYPES[precision]
    model = load_model(checkpoint, cards).to(device=device, dtype=dtype)
    if sync:
        sync()
    loaded = perf_counter() - started
    batch = make_batch(positions, device, model.history_steps)[:-4]
    offsets = np.linspace(0, len(batch[0]) - 1, steps, dtype=int)
    targets, margins = [], []
    if compare:
        reference = load_model(checkpoint, cards).to(device)
        for n in offsets:
            policy, q, _ = reference(*(field[n:n + 1] for field in batch))
            scores = policy + 2 * q.sigmoid()
            ranked = scores.topk(2).values[0]
            targets.append(scores.argmax(1).item())
            margins.append((ranked[0] - ranked[1]).item())
        del reference
    batch = [field.to(dtype=dtype) if field.is_floating_point() else field for field in batch]
    for n in range(warmup):
        model(*(field[n % len(field): n % len(field) + 1] for field in batch))
    if sync:
        sync()
    times, disagreements = [], []
    for position, n in enumerate(offsets):
        inputs = [field[n:n + 1] for field in batch]
        started = perf_counter()
        policy, q, _ = model(*inputs)
        choice = (policy + 2 * q.sigmoid() if compare else policy).argmax(1).item()
        if sync:
            sync()
        times.append((perf_counter() - started) * 1000)
        if not inputs[4][0, choice].item():
            raise RuntimeError("Model selected a masked action")
        if compare and choice != targets[position]:
            disagreements.append(margins[position])
    report = {"parameters": sum(t.numel() for t in model.parameters()),
            "weight_mib": (checkpoint / "state_dict.pt").stat().st_size / 2**20,
            "parameter_mib": sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20,
            "load_ms": loaded * 1000, "p50_ms": median(times), "p95_ms": float(np.quantile(times, .95)),
            "samples": steps, "unique_samples": len(np.unique(offsets)), "torch": torch.__version__,
            "device": device.type, "dtype": precision}
    if compare:
        report.update(choice_disagreements=len(disagreements),
                      disagreement_largest_fp32_margin=max(disagreements, default=None),
                      ranking="policy scores plus twice the action-value probability")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, action="append", required=True)
    cli.add_argument("--positions", type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    cli.add_argument("--dtype", choices=DTYPES, default="float32")
    cli.add_argument("--compare-fp32", action="store_true")
    cli.add_argument("--steps", type=int, default=250)
    cli.add_argument("--warmup", type=int, default=35)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.steps < 1 or args.warmup < 0 or args.output and args.output.exists():
        cli.error("Use positive samples and a fresh output path")
    if args.device == "mps" and not torch.backends.mps.is_available():
        cli.error("MPS is not available in this environment")
    if args.device == "mps" and getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        cli.error("Disable MPS fallback for a reproducible device profile")
    if args.device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA is not available in this environment")
    configure_torch()
    cards = read(CATALOG)
    with np.load(args.positions, allow_pickle=False) as source:
        positions = {key: source[key] for key in FIELDS}
    device = torch.device(args.device)
    record = {str(path): profile(path, cards, positions, device, args.steps, args.warmup,
                                args.dtype, args.compare_fp32)
              for path in args.checkpoint}
    for path in args.checkpoint:
        record[str(path)]["checkpoint_sha256"] = sha256((path / "state_dict.pt").read_bytes()).hexdigest()
        record[str(path)]["positions_sha256"] = sha256(args.positions.read_bytes()).hexdigest()
    if args.output:
        save(args.output, record)
    print(record, flush=True)


if __name__ == "__main__":
    main()
