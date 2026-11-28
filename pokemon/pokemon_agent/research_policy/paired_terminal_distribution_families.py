"""Compare distribution candidates by source family without dropping unchanged games."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..sim import SEATS
from . import live_finalist_value_scale as source
from .paired_terminal_distribution import SUPPORT, predict
from .paired_terminal_distribution_transfer import load_weights, prepare
from .terminal_gate_audit import digest


def pool_effects(rows, pools, scores, margin=.04):
    chosen = {}
    for row, values in zip(rows, scores, strict=True):
        values = values[:len(row["indices"])-1]
        best = int(values.argmax())
        if values[best] >= margin:
            chosen.setdefault((row["pool"], row["seat"]), float(row["targets"][best].mean()))
    return {pool: sum(chosen.get((pool, seat), 0.) for seat in SEATS) / len(SEATS) for pool in pools}


def compare(left, right, pools):
    diffs = [left[pool] - right[pool] for pool in pools]
    return {"gain": sum(diffs) / len(diffs), "ci95": mean_ci(diffs), "pools": len(diffs)}


def run(args):
    if args.output.exists():
        raise ValueError("Use a fresh subgroup report")
    torch.set_num_threads(1)
    started = perf_counter()
    rows, pools, inputs, counts, allowed, _, obs, actions, margins = prepare(args, read(CATALOG))
    design = read(args.label_design)
    cohorts = {}
    for panel in design["cohorts"]:
        if panel["fold"] == "held":
            registration = args.label_design.parent / f"live-finalist-capture-{panel['key']}" / "completed.json"
            cohorts[panel["rival"]] = list(read(registration)["pools"])
    if set().union(*(set(block) for block in cohorts.values())) != set(pools):
        raise ValueError("The paired subgroup denominators differ from the registered pools")
    indices = {family: [i for i, row in enumerate(rows) if row["family"] == family] for family in cohorts}
    input_tensors = [value.to(args.device) for value in (obs, actions, margins)]
    arms, estimates_by_pool = {}, {}
    for folder in args.training:
        fitted = folder / "report.json"
        inputs[str(fitted)] = digest(fitted)
        for name, facts in read(fitted)["models"].items():
            weight = folder / name / "selected.pt"
            if name in arms or digest(weight) != facts["sha256"]:
                raise ValueError("A fixed checkpoint is missing or duplicated")
            inputs[str(weight)] = facts["sha256"]
            inputs[str(weight.with_name("config.json"))] = digest(weight.with_name("config.json"))
            model = load_weights(weight, allowed, args.device)
            probabilities = predict(model, *input_tensors).cpu().numpy()
            predicted = probabilities @ np.asarray(SUPPORT)
            estimates = {"mean": predicted, "risk": predicted - .10 * probabilities[..., :2].sum(-1)}
            estimates_by_pool[name] = pool_effects(rows, pools, estimates["mean"])
            arms[name] = {"models": facts["parameters"], "cohorts": {}}
            for family, chosen in indices.items():
                arms[name]["cohorts"][family] = {
                    key: source.measure([rows[i] for i in chosen], cohorts[family],
                         np.pad(value[chosen], ((0, 0), (1, 0))), .04)
                    for key, value in estimates.items()}
            del model
            print(name, {family: round(data["mean"]["gated_effect_per_source_game"]["mean"] * 100, 3)
                         for family, data in arms[name]["cohorts"].items()}, flush=True)
    inputs[str(Path(__file__))] = digest(Path(__file__))
    if any(digest(Path(path)) != sha for path, sha in inputs.items()):
        raise ValueError("A locked subgroup input changed")
    paired = {}
    for name, values in estimates_by_pool.items():
        if name.endswith("-distribution"):
            other = estimates_by_pool[name.replace("-distribution", "-mean")]
            paired[name] = {"all": compare(values, other, pools)} | {
                family: compare(values, other, block) for family, block in cohorts.items()}
    largest = max((k for k in arms if k.endswith("-distribution")), key=lambda x: arms[x]["models"])
    smallest = min((k for k in arms if k.endswith("-distribution")), key=lambda x: arms[x]["models"])
    paired["largest_vs_smallest_distribution"] = compare(estimates_by_pool[largest], estimates_by_pool[smallest], pools)
    save(args.output, {"inputs": inputs, "arms": arms, "groups": {group: len(block)*2 for group, block in cohorts.items()},
         "scope": "development counterfactual replay by opponent family", "projection": dict(counts), "paired": paired,
         "api_attempts": 0, "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("label-design", "labels", "source", "runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--training", type=Path, action="append", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    run(parser.parse_args())
