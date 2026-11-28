"""Profile a frozen finalist inference bundle with Windows CPU/CUDA or Apple MPS."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..draft_league import read, save
from .battle_horizon_audit import latency, load
from .live_finalist_value_scale import predict
from .terminal_gate_audit import digest


def run(args):
    if args.output.exists():
        raise ValueError("Use a new device profile report")
    torch.set_num_threads(1)
    spec = read(args.bundle)
    inputs = args.bundle.with_name(spec["file"])
    if digest(inputs) != spec["sha256"]:
        raise ValueError("The frozen menu inputs do not match the bundle")
    with np.load(inputs, allow_pickle=False) as data:
        obs, actions = (torch.as_tensor(data[name]) for name in ("obs", "actions"))
        allowed, sizes = data["allowed"].tolist(), data["sizes"].tolist()
    if obs.shape[0] != len(sizes) or actions.shape[0] != len(sizes) or any(
            not 2 <= n <= actions.shape[1] for n in sizes):
        raise ValueError("The portable menu contains a malformed action set")
    output = {}
    for path in args.checkpoint:
        sha = digest(path)
        details = spec["models"].get(sha)
        if details is None or digest(path.parent / "config.json") != details["config_sha256"]:
            raise ValueError("Use a checkpoint from the declared capacity comparison")
        model = load(path, allowed, args.device)
        scores = predict(model, obs, actions, args.device)
        if not np.isfinite(scores).all():
            raise RuntimeError("A device produced invalid action values")
        scores = [row[:n].tolist() for row, n in zip(scores, sizes, strict=True)]
        order = [sorted(range(len(row)), key=row.__getitem__, reverse=True) for row in scores]
        output[details["name"]] = {"device_latency": latency(model, obs, actions, args.device),
                                  "scores": scores, "rankings": order}
        print(details["name"], output[details["name"]]["device_latency"], flush=True)
        del model
    save(args.output, {"device": args.device, "bundle_sha256": digest(args.bundle), "menus": len(sizes),
         "scope": "single-menu network forward from ready inputs", "models": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
