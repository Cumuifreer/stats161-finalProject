"""Fit existing Battle policies to relative terminal value on actual search finalists."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS
from .battle_finalists import MODEL_MARGIN, SCORE_MARGIN
from .native_preview_search import ANCHOR
from .pikapro_league import load_policy
from .terminal_gate_audit import digest


MAX_OPTIONS = 5


def read_panels(paths, allowed):
    frames = {"train": [], "held": []}
    seen = set()
    inputs = []
    count = {}
    for path in paths:
        start, end = (path / name for name in ("registration.json", "report.json"))
        inputs.extend((start, end))
        registration, report = read(start), read(end)
        pools = registration["pools"]
        if (not seen.isdisjoint(pools.values()) or pools != report["pools"] or pools.keys() != report["samples"].keys()
                or len(set(pools.values())) != len(pools)):
            raise ValueError("Duplicate or incomplete finalist pools")
        seen.update(pools.values())
        fold = registration["split"]
        source = registration["opponent"]
        count[source] = count.get(source, 0) + len(pools)
        for root, checksum in report["samples"].items():
            file = path / "samples" / f"{root}.json"
            if checksum != digest(file):
                raise ValueError("The collected finalist label changed")
            match = read(file)
            if set(match) != set(SEATS):
                raise ValueError("A finalist sample omitted a seat")
            for seat, record in match.items():
                for row in record["frames"]:
                    options, outcomes = row["indices"], np.asarray(row["targets"], dtype=np.float32)
                    if (not 2 <= len(set(options)) == len(options) <= MAX_OPTIONS
                            or not all(0 <= index < len(allowed) for index in options)
                            or row["seat"] != seat or outcomes.shape != (len(options), 2)
                            or not np.isfinite(outcomes).all() or np.any((outcomes < 0) | (outcomes > 1))):
                        raise ValueError(f"Invalid confirmed menu at {root}/{seat}")
                    frames[fold].append(row | {"pool": root, "opponent": source})
    if not all(frames.values()):
        raise ValueError("Both matched training and held positions are required")
    return frames, inputs, count


def tensors(frames, device):
    def pad(key, *, copy_first=False):
        return [list(row[key]) + [row[key][0] if copy_first else 0] * (MAX_OPTIONS - len(row["indices"]))
                for row in frames]

    x = torch.tensor([row["obs"] for row in frames], dtype=torch.float32, device=device)
    moves = torch.tensor(pad("indices"), dtype=torch.long, device=device)
    valid = torch.arange(MAX_OPTIONS, device=device)[None] < torch.tensor(
        [len(row["indices"]) for row in frames], device=device)[:, None]
    target = torch.tensor(pad("targets", copy_first=True), dtype=torch.float32, device=device)
    target = target - target[:, :1]
    relative = .75 * target.mean(2) + .25 * target.min(2).values
    screened = valid & (torch.tensor(pad("mean_search"), device=device) >= -SCORE_MARGIN) & (
        torch.tensor(pad("worst_search"), device=device) >= -.40)
    return x, moves, valid, relative, screened


def scores(model, obs, moves):
    value = model(obs)[0].gather(1, moves)
    return value - value[:, :1]


@torch.inference_mode()
def metrics(model, table, meta):
    obs, moves, valid, target, screened = table
    estimate = scores(model.eval(), obs, moves)
    best, selected = estimate.masked_fill(~screened, -torch.inf).max(1)
    selected = torch.where(best >= MODEL_MARGIN, selected, 0)
    gains = target.gather(1, selected[:, None]).squeeze(1).tolist()
    groups = {}
    for row, gain in zip(meta, gains, strict=True):
        groups.setdefault(row["pool"], []).append(gain)
    paired = list(map(mean, groups.values()))
    return {"changed": selected.count_nonzero().item(), "frames": len(meta), "pools": len(groups),
            "mean_improvement": mean(paired), "paired_ci95": mean_ci(paired),
            "mae": (estimate[valid] - target[valid]).abs().mean().item()}


def run(args):
    if (args.output.exists() or min(args.batch, args.updates) < 1 or len(set(args.start)) != len(args.start)
            or args.train_pools_per_opponent is not None and args.train_pools_per_opponent < 1):
        raise ValueError("Use a new output, distinct starts and positive optimization settings")
    allowed = np.asarray(read(ANCHOR.parent / "config.json")["action_indices"])
    groups, inputs, opponent_counts = read_panels(args.panel, allowed)
    training_pools = {}
    for row in groups["train"]:
        training_pools.setdefault(row["opponent"], set()).add(row["pool"])
    training_pools = {name: sorted(pools, key=int)[:args.train_pools_per_opponent]
                      for name, pools in training_pools.items()}
    groups["train"] = [row for row in groups["train"] if row["pool"] in training_pools[row["opponent"]]]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    held = tensors(groups["held"], device)
    train = tensors(groups["train"], device)
    files = (Path(__file__), ANCHOR.parent / "config.json", *inputs, *args.start,
             *(path.parent / "config.json" for path in args.start))
    hashes = {str(path): digest(path) for path in files}
    settings = {"source": hashes, "pools": opponent_counts, "batch": args.batch, "updates": args.updates,
                "selected_training_roots": training_pools, "draws": args.updates * args.batch,
                "seed": args.seed, "api_attempts": 0}
    save(args.output / "registration.json", settings)
    report = {}
    for start in args.start:
        model, config = load_policy(start, allowed, device)
        if model.action_context is not None or config.get("rosters", "legacy") != "legacy":
            raise ValueError("A Battle finalist checkpoint requires the deployed observation")
        width = str(config["network"]["width"])
        if width in report:
            raise ValueError("Compare distinct base widths")
        warm = metrics(model, held, groups["held"])
        count = sum(p.numel() for p in model.parameters())
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        rng = torch.Generator(device=device).manual_seed(args.seed)
        torch.manual_seed(args.seed)
        model.train()
        for _ in range(args.updates):
            sample = torch.randint(len(train[0]), (args.batch,), device=device, generator=rng)
            obs, moves, mask, target, _ = [field[sample] for field in train]
            mask = mask[:, 1:]
            value = scores(model, obs, moves)[:, 1:]
            losses = F.smooth_l1_loss(value, target[:, 1:], beta=.20, reduction="none")
            loss = (losses * mask).sum() / mask.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        torch.cuda.synchronize()
        elapsed = perf_counter() - started
        after = metrics(model, held, groups["held"])
        report[width] = {"parameters": count, "before": warm, "after": after,
                         "seconds": elapsed, "peak_allocated": torch.cuda.max_memory_allocated()}
        folder = args.output / width
        save(folder / "config.json", config | {"num_parameters": count, "finalist_supervision": "two public terminal controllers",
                                             "source_sha256": hashes[str(start)]})
        torch.save(model.state_dict(), folder / "selected.pt")
        del optimizer, model
        print(width, report[width], flush=True)
    if {str(path): digest(path) for path in files} != hashes:
        raise RuntimeError("A finalist fit input changed")
    save(args.output / "report.json", settings | {"models": report, "frames": {k: len(v) for k, v in groups.items()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--start", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-pools-per-opponent", type=int)
    for name, default in (("batch", 128), ("updates", 600), ("seed", 20261128)):
        parser.add_argument(f"--{name}", type=int, default=default)
    run(parser.parse_args())
