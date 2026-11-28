"""Measure native policy checkpoint latency without the simulator process."""

import argparse
from hashlib import sha256
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch

from ..draft_league import read, save
from .pikapro_selfplay import PolicyValue


def held_frames(data, limit, seed):
    manifest = read(data / "completed.json")
    groups = []
    for name, digest in manifest["sha256"].items():
        path = data / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("The registered inference input changed")
        with np.load(path, allow_pickle=False) as shard:
            rows = np.flatnonzero(shard["held"])
            if len(rows):
                groups.append(tuple(shard[key][rows] for key in ("obs", "features", "mask")))
    group = [np.concatenate(parts) for parts in zip(*groups, strict=True)]
    positions = np.random.default_rng(seed).choice(len(group[0]), min(limit, len(group[0])), replace=False)
    obs, tokens, bits = [column[positions] for column in group]
    legal = np.unpackbits(bits, axis=-1, count=len(manifest["action_indices"])).astype(bool)
    return obs.astype(np.float32), tokens.astype(np.float32), legal, manifest["action_indices"]


@torch.inference_mode()
def measure(model, observations, legal, device, dtype, warmup):
    inputs = torch.from_numpy(observations)
    mask = torch.from_numpy(legal)
    model = model.to(device=device, dtype=dtype).eval()

    def move(i):
        logits, _ = model(inputs[i].to(device=device, dtype=dtype))
        return int(logits.float().masked_fill(~mask[i].to(device), -torch.inf).argmax().item())

    for i in range(warmup):
        move(i % len(inputs))
    times, actions = [], []
    for i in range(len(inputs)):
        before = perf_counter_ns()
        actions.append(move(i))
        times.append((perf_counter_ns() - before) / 1_000_000)
    return actions, {f"p{p}_ms": float(np.quantile(times, p / 100)) for p in (50, 95, 99)}


def run(args):
    device = torch.device(args.device)
    if (device.type == "mps" and not torch.backends.mps.is_available()
            or device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"{device} is unavailable on this machine")
    torch.set_num_threads(args.threads)
    dtype = getattr(torch, args.dtype)
    obs, tokens, legal, actions = held_frames(args.data, args.frames, args.seed)
    results = {}
    for checkpoint in args.checkpoint:
        config = read(checkpoint.parent / "config.json")
        if config["action_indices"] != actions or config.get("rosters", "legacy") != "legacy":
            raise ValueError("The selected frames match legacy and action-aware policies without appended roster identifiers")
        frames = obs
        if config["network"].get("action_vocab"):
            features = tokens if config["typing"] == "visible" else np.zeros_like(tokens)
            frames = np.concatenate((frames, features), axis=1)
        model = PolicyValue(**config["network"])
        weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(weights, strict=True)
        reference, fp32 = measure(model, frames, legal, torch.device("cpu"), torch.float32, args.warmup)
        if device.type == "cpu" and dtype == torch.float32:
            predictions, performance = reference, fp32
        else:
            predictions, performance = measure(model, frames, legal, device, dtype, args.warmup)
        parameters = sum(t.numel() for t in model.parameters())
        results[str(checkpoint)] = {"sha256": sha256(checkpoint.read_bytes()).hexdigest(),
             "parameters": parameters, "parameter_mib": parameters * torch.tensor([], dtype=dtype).element_size() / 2**20,
             "actions_changed_vs_cpu_fp32": sum(a != b for a, b in zip(reference, predictions, strict=True)),
             "latency": performance, "cpu_fp32_latency": fp32}
        print(str(checkpoint), performance, flush=True)
    save(args.output, {"models": results, "frames": len(obs), "threads": args.threads, "device": args.device,
         "dtype": args.dtype, "os": platform.system(), "architecture": platform.machine(), "torch": str(torch.__version__),
         "scope": "one decision with device transfer and legal masking, player channel and Showdown excluded",
         "data_sha256": sha256((args.data / "completed.json").read_bytes()).hexdigest()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--frames", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--seed", type=int, default=8305)
    args = parser.parse_args()
    if args.output.exists() or min(args.frames, args.threads, args.warmup) < 1:
        parser.error("Use a fresh output and positive sample counts")
    run(args)
