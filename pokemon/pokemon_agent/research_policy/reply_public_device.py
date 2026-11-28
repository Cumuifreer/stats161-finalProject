"""Compare the saved public-reply weights on portable inference backends."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_league import read, save
from .joint_reply_net import JointReplyNetwork
from .reply_public_fit import PublicMenus, mixed_distribution
from .terminal_gate_audit import digest


@torch.inference_mode()
def run_samples(net, batches, device, share):
    net.to(device)
    sync = None if device == "cpu" else torch.cuda.synchronize if device == "cuda" else torch.mps.synchronize

    def evaluate(inputs):
        values = mixed_distribution(net, inputs, share)
        ranks = values.masked_fill(~inputs["legal"], -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :7]
        return values, ranks

    first = {name: tensor.to(device) for name, tensor in batches[0].items()}
    for _ in range(3):
        evaluate(first)
    samples, ranks, values = [], [], []
    for batch in batches:
        inputs = {name: tensor.to(device) for name, tensor in batch.items()}
        if sync:
            sync()
        start = perf_counter()
        probability, ranked = evaluate(inputs)
        if sync:
            sync()
        samples.append((perf_counter() - start) * 1000)
        values.append(probability.cpu().numpy())
        ranks.append(ranked.cpu().tolist())
    return values, ranks, {"positions": len(samples), "p50_ms": float(np.median(samples)),
                           "p95_ms": float(np.quantile(samples, .95))}


def run(args):
    if args.output.exists() or args.samples < 1 or len(set(args.device)) != len(args.device):
        raise ValueError("Use distinct available devices, a positive sample count and fresh output")
    if ("cuda" in args.device and not torch.cuda.is_available()
            or "mps" in args.device and not torch.backends.mps.is_available()):
        raise ValueError("A requested inference device is unavailable")
    lock = {str(args.design): digest(args.design)}
    design = read(args.design)
    training = args.study / "training.json"
    report = read(training)
    if report["design_sha256"] != lock[str(args.design)]:
        raise ValueError("The inference design differs from training")
    held = PublicMenus(args.design.parent, [x for x in design["cohorts"] if x["fold"] == "held"], "cpu")
    chosen = np.linspace(0, len(held.roots) - 1, num=min(args.samples, len(held.roots)), dtype=int)
    batches = [held.batch(np.asarray([row])) for row in chosen]
    lock.update(held.inputs)
    lock[str(training)] = digest(training)
    results = {}
    for name, setup in report["models"].items():
        path = args.study / name / "selected.pt"
        checksum = digest(path)
        if checksum != setup["selected_sha256"]:
            raise ValueError("A portable checkpoint differs from the fitted model")
        lock[str(path)] = checksum
        net = JointReplyNetwork(**setup["architecture"]).eval()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        results[name] = {"parameter_bytes": sum(p.numel() * p.element_size() for p in net.parameters()),
                         "stored_bytes": path.stat().st_size, "devices": {}}
        references = None
        for device in args.device:
            values, order, metrics = run_samples(net, batches, device, design["learned_share"])
            if references is None:
                references = values, order
            original, original_order = references
            results[name]["devices"][device] = metrics | {"same_ranked_positions": sum(
                a == b for a, b in zip(original_order, order, strict=True)),
                "maximum_probability_error": float(max(np.abs(a - b).max() for a, b in zip(original, values, strict=True)))}
    if any(digest(Path(file)) != sha for file, sha in lock.items()):
        raise RuntimeError("A profiling input changed")
    save(args.output, {"scope": "identical prepared batches, transfer outside the scoring clock", "reference": args.device[0],
         "profiles": results, "inputs": lock, "api_calls": 0})
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "study", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), action="append", required=True)
    parser.add_argument("--samples", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args)
