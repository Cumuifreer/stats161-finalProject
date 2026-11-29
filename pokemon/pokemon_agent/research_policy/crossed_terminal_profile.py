"""Profile the crossed outcome model on ready menus on Windows or Apple MPS."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_league import read, save
from .crossed_terminal_train import CrossedDistribution, THRESHOLD
from .paired_terminal_distribution import SUPPORT, EntityPolicy
from .terminal_gate_audit import digest


@torch.inference_mode()
def measure(model, obs, indices, margins, sizes, device):
    support = torch.as_tensor(SUPPORT, device=device)
    sync = {"cpu": lambda: None, "cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}[device]

    def score(i):
        n = sizes[i]
        logits = model.compare(obs[i:i+1], indices[i:i+1, :n], margins[i:i+1, :n])
        return (logits.float().softmax(-1) @ support).min(-1).values[0]

    for i in range(min(12, len(sizes))):
        score(i)
    sync()
    samples, decisions, values = [], [], []
    for i in range(len(sizes)):
        start = perf_counter()
        candidate = score(i)
        sync()
        samples.append((perf_counter() - start) * 1000)
        scores = candidate.cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("The scorer produced a nonfinite candidate")
        bounds = margins[i, 1:sizes[i]].cpu().numpy()
        allowed = (bounds[:, 0] >= -.20) & (bounds[:, 1] >= -.40)
        ranked = np.where(allowed, scores, -np.inf)
        j = int(ranked.argmax())
        decisions.append(j + 1 if ranked[j] >= THRESHOLD else 0)
        values.append(scores.tolist())
    return {"p50_ms": float(np.quantile(samples, .50)), "p95_ms": float(np.quantile(samples, .95)),
            "max_ms": max(samples), "gate_choices": decisions, "worst_style_scores": values}


def run(args):
    if args.output.exists():
        raise ValueError("Use a fresh output")
    if (args.device == "mps" and not torch.backends.mps.is_available()
            or args.device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"This installation has no {args.device} device")
    torch.set_num_threads(1)
    manifest = read(args.bundle)
    data = args.bundle.with_suffix(".npz")
    if digest(data) != manifest["sha256"]:
        raise ValueError("The ready observation bundle differs from its manifest")
    with np.load(data, allow_pickle=False) as inputs:
        obs, indices, margins = (torch.as_tensor(inputs[k]).to(args.device) for k in ("obs", "actions", "margins"))
        sizes, allowed = (inputs[k].tolist() for k in ("sizes", "allowed"))
    if (not sizes or len(sizes) != obs.shape[0] or indices.shape[0] != len(sizes)
            or margins.shape != (*indices.shape, 2) or any(not 2 <= n <= indices.shape[1] for n in sizes)):
        raise ValueError("The observation and legal menu shapes do not match")
    results = {}
    report = read(args.training / "report.json")["models"]
    for name, stats in report.items():
        if not name.endswith("-crossed"):
            continue
        path = args.training / name / "selected.pt"
        config = read(path.parent / "config.json")
        if digest(path) != stats["sha256"] or config["action_indices"] != allowed:
            raise ValueError("The profile checkpoint does not match the registered action ordering")
        model = CrossedDistribution(EntityPolicy(**config["network"]))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model = model.eval().to(args.device)
        measured = measure(model, obs, indices, margins, sizes, args.device)
        results[name] = measured | {"parameters": stats["parameters"], "weight_sha256": stats["sha256"]}
        if args.device == "mps":
            results[name]["mps_current_memory_mib"] = torch.mps.current_allocated_memory() / 2**20
        print(name, measured["p95_ms"], sum(value > 0 for value in measured["gate_choices"]), flush=True)
        del model
    save(args.output, {"device": args.device, "menus": len(sizes), "bundle_sha256": digest(args.bundle),
         "models": results, "scope": "single ready menu after projection, timing excludes final threshold and validation"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "training", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    run(parser.parse_args())
