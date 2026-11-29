"""Measure paired teacher labels and single-decision ranker portability."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_league import read, save
from .frozen_preview_distill import load_panel, scores_for
from .pikapro_league import load_policy
from .pikapro_paired_lineups import selected_index
from .terminal_gate_audit import digest


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def timed_model(path, panel, device, repeat):
    expected = np.asarray(read(path.parent / "config.json")["action_indices"], dtype=np.int64)
    model, _ = load_policy(path, expected, device)
    model.eval()
    obs, choices = (torch.from_numpy(value).to(device) for value in panel[:2])
    for _ in range(5):
        scores_for(model, obs[:1], choices[:1])
    sync(device)
    timings, selected = [], []
    for _ in range(repeat):
        for sample, menu in zip(obs.split(1), choices.split(1), strict=True):
            started = perf_counter()
            idx = selected_index(scores_for(model, sample, menu))
            sync(device)
            selected.append(idx.item())
            timings.append((perf_counter() - started) * 1e3)
    return {"decisions": len(timings), "median_ms": float(np.median(timings)),
            "p95_ms": float(np.quantile(timings, .95)), "choices": selected}


def run(args):
    if (args.output.exists() or args.repeat < 1 or args.threads < 1
            or len(set(args.model)) != len(args.model) or len(set(args.device)) != len(args.device)):
        raise ValueError("Use a fresh output, distinct profiles, and positive repeat and thread counts")
    if "cuda" in args.device and not torch.cuda.is_available() or "mps" in args.device and not torch.backends.mps.is_available():
        raise RuntimeError("The requested PyTorch backend is unavailable")
    torch.set_num_threads(args.threads)
    panels = [load_panel(path) for path in args.panel]
    folds = {name: tuple(np.concatenate(parts) for parts in zip(*(panel[name] for panel in panels), strict=True))
             for name in ("train", "held")}
    labels = {}
    for name, (_, _, frozen, joint) in folds.items():
        x, y = (value[:, :, 1:] - value[:, :, :1] for value in (frozen, joint))
        labels[name] = {"pools": len(frozen), "branch_differences": x.size, "same": int((x == y).sum()),
                        "opposing_signs": int((x * y < 0).sum()), "frozen_mean": float(x.mean()),
                        "joint_mean": float(y.mean())}
    outcomes = {}
    for path in args.model:
        cases = {device: timed_model(path, folds["held"], device, args.repeat) for device in args.device}
        first = cases[args.device[0]]["choices"]
        for probe in cases.values():
            probe["matches_reference"] = sum(x == y for x, y in zip(first, probe["choices"], strict=True))
        outcomes[str(path)] = {"sha256": digest(path), "weights_bytes": path.stat().st_size, "profiles": cases}
    save(args.output, {"models": outcomes, "labels": labels, "threads": args.threads,
                       "backend_reference": args.device[0], "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--model", type=Path, action="append", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    run(parser.parse_args())
