"""Time paired action scoring and compare the original HorizonPolicy on the same held positions."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_league import save
from .battle_action_effect_train import MIN_SEARCH, SCORE_MARGIN, THRESHOLD, evaluate, load, load_panels, predict, table
from .terminal_gate_audit import digest


def choices(values, data):
    reference = values - values[:, :1]
    margins = data["margins"]
    allowed = data["valid"] & (margins[..., 0] >= -SCORE_MARGIN) & (margins[..., 1] >= MIN_SEARCH)
    best, index = reference.masked_fill(~allowed, -torch.inf).max(1)
    return torch.where(best >= THRESHOLD, index, 0).cpu().tolist()


@torch.inference_mode()
def measure(model, data, device, limit):
    sync = None if device == "cpu" else torch.cuda.synchronize if device == "cuda" else torch.mps.synchronize
    options = ("obs", "actions", "margins")
    probe = [data[key][:1] for key in options]
    for _ in range(3):
        model(*probe)
    if sync:
        sync()
    times = []
    for row in range(limit):
        batch = [data[key][row:row+1] for key in options]
        start = perf_counter()
        model(*batch)[0].sigmoid()
        if sync:
            sync()
        times.append((perf_counter() - start) * 1000)
    return {"requests": len(times), "median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95))}


def run(args):
    if args.output.exists() or args.samples < 1 or len(set(args.device)) != len(args.device):
        raise ValueError("Use a fresh output, distinct devices and a positive sample count")
    if ("cuda" in args.device and not torch.cuda.is_available()
            or "mps" in args.device and not torch.backends.mps.is_available()):
        raise ValueError("An explicitly chosen PyTorch backend is unavailable")
    torch.set_num_threads(1)
    rows, sources, _ = load_panels(args.panel)
    references = [*(Path(path) for path in sources), *args.parent, *args.checkpoint]
    references.extend(path.parent / "config.json" for path in (*args.parent, *args.checkpoint))
    lock = {str(path): digest(path) for path in references}
    held = rows["held"]
    data = {key: table(held, key) for key in args.device}
    results = {}
    checks = [(path, True) for path in args.parent] + [(path, False) for path in args.checkpoint]
    for path, is_parent in checks:
        name = path.parent.name + ("-parent" if is_parent else "")
        if name in results:
            raise ValueError("Choose distinct checkpoint directories")
        cohorts, first, diagnostics = {}, None, None
        for device, inputs in data.items():
            model, _ = load(path, device, horizon=is_parent)
            model.eval()
            observed = predict(model, inputs)
            selected = choices(observed, inputs)
            if first is None:
                first = selected
                diagnostics = evaluate(observed, inputs, held)
            cohorts[device] = measure(model, inputs, device, min(args.samples, len(held))) | {
                "menu_choices_equal_reference": sum(a == b for a, b in zip(selected, first, strict=True))}
        results[name] = {"device": cohorts, "held": diagnostics, "weight_bytes": path.stat().st_size,
                         "sha256": lock[str(path)]}
    if any(digest(Path(path)) != sha for path, sha in lock.items()):
        raise RuntimeError("A profile input changed")
    save(args.output, {"scope": "batch-one scoring of recorded public finalist menus",
         "reference": args.device[0], "positions": len(held), "groups": results, "api_attempts": 0})
    print({key: val["device"] for key, val in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True, action="append")
    parser.add_argument("--parent", type=Path, default=[], action="append")
    parser.add_argument("--checkpoint", type=Path, required=True, action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True, action="append")
    run(parser.parse_args())
