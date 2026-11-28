"""Measure cross-policy label coverage at matched pool, menu and training budgets."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from ..draft_leaf import CATALOG
from ..draft_league import read, save
from . import battle_action_effect_train as effects
from . import battle_horizon_train as horizon
from . import paired_terminal_distribution as model
from .paired_terminal_distribution_families import compare, pool_effects
from .paired_terminal_distribution_transfer import distinct, prepare
from .terminal_gate_audit import digest


def panels(rows, sources, seed, count, menus):
    indexed = {rival: defaultdict(list) for rival in sources}
    for pool, rival, frame in rows:
        indexed[rival][pool].append((pool, rival, frame))
    rng = np.random.default_rng(seed)
    order = {rival: rng.permutation(sorted(indexed[rival]))[:count].tolist() for rival in sources}
    if len(sources) != 2 or count < 2 or count % 2 or any(len(pools) != count for pools in order.values()):
        raise ValueError("Select an even matched pool count for two source policies")
    for pools in indexed.values():
        for frames in pools.values():
            rng.shuffle(frames)
    designs = {rival: {rival: order[rival]} for rival in sources}
    designs["mixed"] = {rival: order[rival][:count // 2] for rival in sources}
    outputs = {}
    for name, controls in designs.items():
        by_rival = {}
        for rival, pools in controls.items():
            frames = [indexed[rival][pool] for pool in pools]
            limit = menus // len(controls)
            if len(pools) > limit or sum(map(len, frames)) < limit or menus % len(controls):
                raise ValueError("The matching menu budget cannot cover each selected pool and family")
            # Round-robin across pools so a few long games cannot dominate an arm.
            by_rival[rival] = [bucket[i] for i in range(max(map(len, frames))) for bucket in frames if len(bucket) > i][:limit]
        outputs[name] = [row for group in by_rival.values() for row in group]
    return designs, outputs


def run(args):
    if args.output.exists() or not torch.cuda.is_available():
        raise ValueError("Use a fresh output and an available CUDA device")
    started = perf_counter()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    design = read(args.design)
    recipe = Path(design["recipe"])
    if digest(recipe) != design["recipe_sha256"] or design["max_api_attempts"]:
        raise ValueError("The registered training recipe changed")
    spec = read(recipe)
    with patch.object(effects, "frame", model.paired_frame):
        rows, inputs, cohorts = effects.load_panels(list(map(Path, spec["effect_panels"])))
    source = Path(spec["trajectories"])
    _, trajectory, _, observations, subsets = horizon.load_data(source, "cuda")
    labels, live_pools, live_inputs, _, allowed, _, obs, actions, margins = prepare(args, read(CATALOG))
    distinct(live_pools, {"new_pools": 0}, spec)
    inputs.update(live_inputs)
    if trajectory["action_indices"] != allowed:
        raise ValueError("The policy and read-only replay use different legal action order")
    assignment, samples = panels(rows["train"], design["sources"], design["pool_seed"],
                                 design["training_pools"], design["unique_menus"])
    starts = list(map(Path, spec["starting_weights"]))
    paths = (Path(__file__), args.design, recipe, source / "registration.json", source / "completed.json",
             Path(model.__file__), Path(horizon.__file__), Path(effects.__file__), *starts,
             *(path.parent / "config.json" for path in starts))
    inputs.update({str(path): digest(path) for path in paths})
    source_pools = {}
    for panel in read(args.label_design)["cohorts"]:
        if panel["fold"] == "held":
            path = args.label_design.parent / f"live-finalist-capture-{panel['key']}" / "completed.json"
            source_pools[panel["rival"]] = list(read(path)["pools"])
    if set().union(*(set(group) for group in source_pools.values())) != set(live_pools):
        raise ValueError("A registered replay opponent lost its pool denominator")
    save(args.output / "registration.json", {"inputs": inputs, "cohorts": cohorts, "pool_assignments": assignment,
         "unique_menus": {name: len(panel) for name, panel in samples.items()}, "api_attempts": 0,
         "new_pools": 0, "scope": "matched data-diversity ablation on previously collected development data"})
    holdout = effects.table(rows["held"], "cuda")
    ready = [tensor.cuda() for tensor in (obs, actions, margins)]
    tables = {name: effects.table(data, "cuda") for name, data in samples.items()}
    reports, contrasts = {}, {}
    for start in starts:
        estimates = {}
        for cohort, data in tables.items():
            torch.manual_seed(spec["seed"])
            head, config = model.load_start(start, allowed, "cuda")
            fit = model.train(head, {"train": data, "held": holdout}, rows["held"], observations,
                              subsets["full"], spec, "distribution")
            key = f"width-{config['network']['width']}"
            location = args.output / f"{key}-{cohort}"
            weights = location / "selected.pt"
            count = sum(p.numel() for p in head.parameters())
            save(location / "config.json", config | {"parameters": count, "distribution_objective": "distribution"})
            torch.save(head.state_dict(), weights)
            scores = model.predict(head, *ready).cpu().numpy() @ np.asarray(model.SUPPORT)
            estimates[cohort] = pool_effects(labels, live_pools, scores)
            zeros = dict.fromkeys(live_pools, 0.)
            results = {family: compare(estimates[cohort], zeros, ids) for family, ids in source_pools.items()}
            summary = fit | {"parameters": count, "sha256": digest(weights), "replay": results,
                             "all_replay": compare(estimates[cohort], zeros, live_pools),
                             "sampled_pairs": spec["pair_batch"] * spec["steps"],
                             "sampled_trajectory": spec["trajectory_batch"] * spec["steps"]}
            reports[location.name] = summary
            save(location / "training.json", summary)
            print(location.name, summary["all_replay"], flush=True)
            del head
        left, right = (estimates[name] for name in design["sources"])
        single = {pool: (left[pool] + right[pool]) / 2 for pool in live_pools}
        contrasts[key] = {name: compare(estimates["mixed"], single, ids)
                          for name, ids in {"all": live_pools, **source_pools}.items()}
    if any(digest(Path(path)) != sha for path, sha in inputs.items()):
        raise RuntimeError("The diversity experiment inputs changed")
    save(args.output / "report.json", {"models": reports, "mixed_vs_average_single": contrasts,
         "wall_seconds": perf_counter() - started,
         "replay_pools": len(live_pools), "replay_projected_menus": len(labels), "api_attempts": 0, "new_pools": 0,
         "hardware": torch.cuda.get_device_name()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "output", "label-design", "labels", "source", "runtime"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
