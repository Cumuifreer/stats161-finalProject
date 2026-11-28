"""Fit a Showdown leaf value and measure its paired action rankings."""

import argparse
from collections import Counter, defaultdict
from gzip import open as gzip_open
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..lab85 import MODELS
from ..planning_refine import robust_scores
from ..sim import fingerprint
from ..value_fit85 import PositionModel
from .terminal_gate_audit import digest


ARMS = {"absolute": (72, 36, 0.), "paired": (72, 36, 1.),
        "paired-wide": (160, 96, 1.)}


def load_cases(folder):
    completed, registration = (read(folder / name) for name in ("completed.json", "registration.json"))
    roots = sorted(map(int, registration["pools"]))
    held = set(roots[registration["train_pools"]:])
    used = set()
    for file, checksum in completed["shards"].items():
        path = folder / file
        if digest(path) != checksum:
            raise ValueError(f"Leaf data changed at {path}")
        with gzip_open(path, "rt", encoding="utf-8") as stream:
            records = json.load(stream)
        for case in records:
            key = (case["pool"], case["seat"])
            if str(key[0]) not in registration["pools"] or key in used:
                raise ValueError("Unregistered or repeated label root")
            if case["held"] != (key[0] in held) or (case["family"] == "ezpe" and not case["held"]):
                raise ValueError("The recorded holdout assignment changed")
            used.add(key)
            yield case


def targets(leaf, counts):
    if "terminal" in leaf:
        counts["already_terminal"] += 1
        return leaf["terminal"]
    scores = [[v for v in style if v is not None] for style in leaf["targets"]]
    counts["continuations"] += sum(len(style) for style in scores)
    counts["incomplete"] += sum(len(all_values) - len(complete)
                                for all_values, complete in zip(leaf["targets"], scores, strict=True))
    return mean(mean(style) for style in scores) if all(scores) else None


def data(cases):
    samples, responses, raw, paired, groups, counts = [], [], [], [], [], Counter()
    for case in cases:
        usable = []
        for index_in_menu, option in enumerate(case["matrix"]):
            if any(cell is None for cell in option):
                if index_in_menu == 0:
                    break
                continue
            row = []
            for cell in option:
                if len(cell) not in (1, 2):
                    raise ValueError("Expected one or two search leaves per branch")
                leaves = []
                for leaf in cell:
                    target = targets(leaf, counts)
                    if target is None:
                        break
                    index = -1
                    if "features" in leaf:
                        index = len(samples)
                        samples.append(leaf["features"])
                        responses.append(target)
                        raw.append(leaf["static"])
                    leaves.append((index, target, leaf["score"]))
                if len(leaves) != len(cell):
                    break
                row.append((leaves[0], leaves[-1]))
            if len(row) == len(option):
                usable.append(row)
            elif index_in_menu == 0:
                break
        if len(usable) < 2:
            counts["not_comparable"] += 1
            continue
        split = 2 if case["held"] else 1 if case["pool"] % 7 == 0 else 0
        indices = set()
        for row in usable:
            for cell in row:
                indices.update(index for index, _, _ in cell if index >= 0)
        if split == 0:
            for left, right in combinations(usable, 2):
                for row1, row2 in zip(left, right, strict=True):
                    for (a, win_a, _), (b, win_b, _) in dict.fromkeys(zip(row1, row2, strict=True)):
                        if min(a, b) >= 0:
                            paired.append((a, b, win_a - win_b))
        groups.append((case["pool"], case["family"], split, sorted(indices), case["weights"], usable))
    arrays = tuple(np.asarray(values, dtype=np.float32) for values in (samples, responses, raw, paired))
    return (*arrays, groups, counts)


def menu_scores(rows, weights, get_value):
    matrix = []
    for row in rows:
        matrix.append([[.38 * get_value(first) + .62 * get_value(second)] for first, second in row])
    return robust_scores(matrix, weights)


def rankings(groups, probabilities, static):
    new_leaf = .68 * 10 * (probabilities - .5) + .32 * static

    def learned_value(leaf):
        address, _, control = leaf
        return float(new_leaf[address]) if address >= 0 else control

    by_family = defaultdict(lambda: defaultdict(list))
    changes = Counter()
    for pool, family, split, _, weights, rows in groups:
        if split != 2:
            continue
        weights = [p / sum(weights) for p in weights]
        count = len(rows)
        old = menu_scores(rows, weights, lambda leaf: leaf[2])
        new = menu_scores(rows, weights, learned_value)
        outcome = menu_scores(rows, weights, lambda leaf: leaf[1])
        winners = [max(range(count), key=scores.__getitem__) for scores in (old, new)]
        control, learned = [index if scores[index] - scores[0] >= .08 else 0
                            for index, scores in zip(winners, (old, new), strict=True)]
        relative = outcome[learned] - outcome[control]
        for name in (family, "all"):
            changes[name] += learned != control
            by_family[name][pool].append(relative)
    return {family: {"positions": sum(map(len, table.values())), "pools": len(table), "changes": changes[family],
                     "paired_terminal_delta": mean(effects := [mean(rows) for rows in table.values()]),
                     "ci95": mean_ci(effects)} for family, table in by_family.items()}


def create_model(size, first, second):
    model = PositionModel(size)
    expected = model.direction[0].out_features, model.direction[2].out_features
    if expected != (first, second):
        model.direction = nn.Sequential(nn.Linear(2*size, first), nn.SiLU(), nn.Linear(first, second), nn.SiLU(), nn.Linear(second, 1))
    return model


def fit(args, name, board, goal, raw, pairs, groups):
    width, depth, coefficient = ARMS[name]
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()
    train, validation, held = (sorted({i for group in groups if group[2] == split for i in group[3]})
                               for split in range(3))
    if not train or not validation or not held or not len(pairs):
        raise ValueError("Fit requires complete train, validation, and held splits")
    train, validation, held = (torch.tensor(split, device=device) for split in (train, validation, held))
    x, y = (torch.from_numpy(data).to(device) for data in (board, goal))
    pa = torch.as_tensor(pairs[:, :2], dtype=torch.long, device=device)
    py = torch.as_tensor(pairs[:, 2], device=device)
    scale = x[train].square().mean((0, 1)).sqrt().clamp_min(.15)
    model = create_model(board.shape[-1], width, depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.012)
    start = perf_counter()
    best, points = None, []
    for step in range(1, args.updates + 1):
        i = train[torch.randint(len(train), (args.batch,), device=device)]
        j = torch.randint(len(pa), (args.batch,), device=device)
        loss = F.binary_cross_entropy_with_logits(model(x[i], scale), y[i])
        if coefficient:
            a, b = model(x[pa[j].reshape(-1)], scale).sigmoid().reshape(-1, 2).unbind(1)
            loss += coefficient * F.smooth_l1_loss(a - b, py[j], beta=.20)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % args.interval == 0 or step == args.updates:
            with torch.inference_mode():
                nll = float(F.binary_cross_entropy_with_logits(model(x[validation], scale), y[validation]))
            point = {"update": step, "validation_nll": nll, "seconds": perf_counter() - start}
            if best is None or nll < best[0]:
                best = nll, step, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            points.append(point)
    model.load_state_dict(best[2])
    with torch.inference_mode():
        probabilities = torch.cat([model(batch, scale).sigmoid() for batch in x.split(4096)])
        reversal = model(x[held].flip(1), scale).sigmoid()
        symmetry = float((probabilities[held] + reversal - 1.).abs().max())
        nll = float(F.binary_cross_entropy(probabilities[held], y[held]))
    folder = args.output / name
    weights = best[2]
    layers = [{"weight": weights[f"direction.{i}.weight"].tolist(), "bias": weights[f"direction.{i}.bias"].tolist()}
              for i in (0, 2, 4)]
    model_info = {"version": 3, "cards": fingerprint(read(CATALOG)), "scale": scale.cpu().tolist(),
                  "pressure": read(MODELS / "value-v2.json")["pressure"], "layers": layers}
    save(folder / "position.json", model_info)
    torch.save(weights, folder / "state_dict.pt")
    result = {"parameters": sum(t.numel() for t in weights.values()), "selected_update": best[1],
              "training_leaves": len(train), "validation_leaves": len(validation), "held_leaves": len(held),
              "training_pairs": len(pairs), "held_nll": nll, "symmetry_error": symmetry, "curves": points,
              "terminal_ranking": rankings(groups, probabilities.cpu().numpy(), raw),
              "gpu_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
              "wall_seconds": perf_counter() - start}
    save(folder / "training.json", result)
    print(name, result["parameters"], nll, result["terminal_ranking"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=23781)
    for name, default in (("updates", 2500), ("interval", 250), ("batch", 384)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if args.output.exists() or min(args.updates, args.interval, args.batch) < 1:
        parser.error("Use a new output and positive update counts")
    registration = args.data / "registration.json"
    completed = args.data / "completed.json"
    save(args.output / "config.json", {"dataset": {p.name: digest(p) for p in (registration, completed)},
         "fit_source": digest(Path(__file__)), "arms": ARMS, "updates": args.updates, "batch": args.batch,
         "seed": args.seed, "api_cost_usd": 0.})
    board, goal, raw, pairs, groups, counts = data(load_cases(args.data))
    trained = {name: fit(args, name, board, goal, raw, pairs, groups) for name in ARMS}
    save(args.output / "report.json", {"counts": dict(counts), "models": trained})


if __name__ == "__main__":
    main()
