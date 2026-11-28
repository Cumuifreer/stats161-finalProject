"""Export and profile fixed paired-distribution inputs on CPU, CUDA or Apple MPS."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_leaf import CATALOG
from ..draft_league import read, save
from .paired_terminal_distribution import SUPPORT
from .paired_terminal_distribution_transfer import load_weights, prepare
from .terminal_gate_audit import digest


def export(args):
    data_file = args.bundle.with_suffix(".npz")
    if args.bundle.exists() or data_file.exists():
        raise ValueError("Use a new menu bundle destination")
    rows, pools, sources, _, allowed, _, obs, actions, margins = prepare(args, read(CATALOG))
    models = {digest(path): {"key": path.parent.name, "config_sha256": digest(path.parent / "config.json")}
              for path in args.checkpoint}
    if len(models) != len(args.checkpoint) or len({m["key"] for m in models.values()}) != len(models):
        raise ValueError("Use distinct checkpoint names and contents")
    data_file.parent.mkdir(parents=True, exist_ok=True)
    with data_file.open("xb") as target:
        np.savez_compressed(target, obs=obs.numpy(), actions=actions.numpy(), margins=margins.numpy(),
                            allowed=np.asarray(allowed), sizes=np.array([len(row["indices"]) for row in rows]))
    save(args.bundle, {"file": data_file.name, "sha256": digest(data_file), "menus": len(rows), "pools": len(pools),
         "models": models, "inputs": sources, "scope": "prior development menus for hardware profiling only"})
    print(f"Exported {len(rows)} menus from {len(pools)} pools", flush=True)


@torch.inference_mode()
def profile(model, obs, actions, margins, sizes, device):
    sync = {"cpu": lambda: None, "cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}[device]
    support = torch.as_tensor(SUPPORT, device=device)
    requests = [(obs[i:i+1], actions[i:i+1, :n], margins[i:i+1, :n]) for i, n in enumerate(sizes)]
    for request in requests[:12]:
        model.compare(*request).float().softmax(-1) @ support
    sync()
    times, scores = [], []
    for request in requests:
        started = perf_counter()
        values = model.compare(*request).float().softmax(-1) @ support
        sync()
        times.append((perf_counter() - started) * 1000.)
        scores.append([0., *values[0].cpu().tolist()])
    if any(not np.isfinite(row).all() for row in scores):
        raise ValueError("The device produced nonfinite paired values")
    totals = {"p50_ms": float(np.quantile(times, .50)), "p95_ms": float(np.quantile(times, .95)),
              "max_ms": max(times), "parameters": sum(p.numel() for p in model.parameters()),
              "parameters_mib": sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20}
    if device == "mps":
        totals["mps_current_allocator_mib"] = torch.mps.current_allocated_memory() / 2**20
        totals["mps_driver_allocator_mib"] = torch.mps.driver_allocated_memory() / 2**20
    elif device == "cuda":
        totals["peak_cuda_allocation_mib"] = torch.cuda.max_memory_allocated() / 2**20
    return totals | {"scores": scores, "top_alternative": [int(np.argmax(row[1:])) + 1 for row in scores]}


def run(args):
    if args.output.exists():
        raise ValueError("Use a new device profile destination")
    if (args.device == "mps" and not torch.backends.mps.is_available()
            or args.device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"This PyTorch installation has no available {args.device} device")
    torch.set_num_threads(1)
    manifest = read(args.bundle)
    path = args.bundle.with_suffix(".npz")
    if manifest["file"] != path.name or digest(path) != manifest["sha256"]:
        raise ValueError("The ready input bundle differs from its manifest")
    with np.load(path, allow_pickle=False) as data:
        obs, actions, margins = [torch.as_tensor(data[name]).to(args.device) for name in ("obs", "actions", "margins")]
        allowed, sizes = data["allowed"].tolist(), data["sizes"].tolist()
    if (not sizes or len(sizes) != obs.shape[0] or len(sizes) != actions.shape[0]
            or margins.shape != (*actions.shape, 2) or any(not 2 <= n <= actions.shape[1] for n in sizes)):
        raise ValueError("The bundle contains misaligned observation or candidate rows")
    models = {}
    for checkpoint in args.checkpoint:
        record = manifest["models"].get(digest(checkpoint))
        if record is None or record["config_sha256"] != digest(checkpoint.parent / "config.json"):
            raise ValueError("The checkpoint does not match the frozen profile specification")
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = load_weights(checkpoint, allowed, args.device).eval()
        results = profile(model, obs, actions, margins, sizes, args.device)
        models[record["key"]] = results
        print(record["key"], results["p95_ms"], flush=True)
        del model
    save(args.output, {"bundle_sha256": digest(args.bundle), "device": args.device, "menus": len(sizes),
         "torch_version": torch.__version__, "scope": "one ready menu per forward, excluding public-state projection",
         "models": models})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    pack = subparsers.add_parser("export")
    for key in ("label-design", "labels", "source", "runtime"):
        pack.add_argument(f"--{key}", type=Path, required=True)
    pack.set_defaults(call=export)
    score = subparsers.add_parser("profile")
    score.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    score.add_argument("--output", type=Path, required=True)
    score.set_defaults(call=run)
    for command in (pack, score):
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, action="append", required=True)
    args = parser.parse_args()
    args.call(args)
