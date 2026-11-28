"""Vary unique paired-outcome training pools at fixed updates and trajectory exposure."""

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
from .paired_terminal_distribution_transfer import distinct, load_weights, prepare
from .terminal_gate_audit import digest


def nested(rows, seed, divisors):
    sources = defaultdict(set)
    for pool, rival, _ in rows:
        sources[rival].add(pool)
    rng = np.random.default_rng(seed)
    shuffled = {rival: rng.permutation(sorted(sources[rival])).tolist() for rival in sorted(sources)}
    cuts = {divisor: {rival: pools[:len(pools) // divisor] for rival, pools in shuffled.items()}
            for divisor in divisors}
    if any(not pools for group in cuts.values() for pools in group.values()):
        raise ValueError("Every cut needs both source opponents")
    return cuts


def run(args):
    if args.output.exists() or not torch.cuda.is_available():
        raise ValueError("Use a fresh checkpoint directory on CUDA")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    protocol = read(args.design)
    original = Path(protocol["reference_training_design"])
    reference_dir = Path(protocol["reference_training"])
    reference = read(reference_dir / "report.json")
    training_log = read(reference_dir / "registration.json")
    spec = read(original)
    if training_log["inputs"].get(str(original)) != digest(original):
        raise ValueError("The reference checkpoints do not share the base recipe")
    started = perf_counter()
    with patch.object(effects, "frame", model.paired_frame):
        rows, inputs, cohorts = effects.load_panels(list(map(Path, spec["effect_panels"])))
    source = Path(spec["trajectories"])
    _, trajectory, _, observations, subsets = horizon.load_data(source, "cuda")
    held_rows, live_pools, live_inputs, _, allowed, _, obs, actions, margins = prepare(args, read(CATALOG))
    distinct(live_pools, training_log, spec)
    inputs.update(live_inputs)
    if allowed != trajectory["action_indices"]:
        raise ValueError("Training and evaluation legal actions disagree")
    cuts = nested(rows["train"], protocol["pool_seed"], protocol["divisors"])
    comparisons = {}
    starts = list(map(Path, spec["starting_weights"]))
    references = {path: reference_dir / f"width-{read(path.parent / 'config.json')['network']['width']}-distribution"
                  / "selected.pt" for path in starts}
    files = [args.design, original, Path(__file__), Path(model.__file__), Path(effects.__file__),
             Path(horizon.__file__), source / "registration.json", source / "completed.json",
             reference_dir / "report.json", reference_dir / "registration.json", *starts,
             *references.values(), *(p.parent / "config.json" for p in (*starts, *references.values()))]
    inputs.update({str(path): digest(path) for path in files})
    save(args.output / "registration.json", {"inputs": inputs, "panels": cohorts, "nested_source_pools": cuts,
         "comparison": "fixed compute, paired-pool coverage only", "new_pools": 0, "api_attempts": 0})
    holdout = effects.table(rows["held"], "cuda")
    ready = [tensor.cuda() for tensor in (obs, actions, margins)]
    trained = {}
    for path in starts:
        ref_path = references[path]
        ref_name = ref_path.parent.name
        if reference["models"][ref_name]["sha256"] != inputs[str(ref_path)]:
            raise ValueError("The full-data reference checkpoint changed")
        ref = load_weights(ref_path, allowed, "cuda")
        original_values = model.predict(ref, *ready).cpu().numpy() @ np.asarray(model.SUPPORT)
        baseline = pool_effects(held_rows, live_pools, original_values)
        del ref
        comparisons[ref_name] = {"d1": compare(baseline, dict.fromkeys(live_pools, 0.), live_pools)}
        for divisor, group in cuts.items():
            selected = {pool for subset in group.values() for pool in subset}
            panel = [row for row in rows["train"] if row[0] in selected]
            torch.manual_seed(spec["seed"])
            head, config = model.load_start(path, allowed, "cuda")
            panels = {"train": effects.table(panel, "cuda"), "held": holdout}
            report = model.train(head, panels, rows["held"], observations, subsets["full"], spec, "distribution")
            name = f"{ref_name}-d{divisor}"
            output = args.output / name
            weights = output / "selected.pt"
            count = sum(p.numel() for p in head.parameters())
            save(output / "config.json", config | {"distribution_objective": "distribution", "parameters": count})
            torch.save(head.state_dict(), weights)
            values = model.predict(head, *ready).cpu().numpy() @ np.asarray(model.SUPPORT)
            paired = pool_effects(held_rows, live_pools, values)
            replay = {"absolute": compare(paired, dict.fromkeys(live_pools, 0.), live_pools),
                      "versus_full_data": compare(paired, baseline, live_pools)}
            trained[name] = report | {"parameters": count, "paired_training_pools": len(selected),
                "paired_training_menus": len(panel), "paired_samples": spec["steps"] * spec["pair_batch"],
                "trajectory_samples": spec["steps"] * spec["trajectory_batch"], "sha256": digest(weights)}
            save(output / "training.json", trained[name])
            comparisons[ref_name][f"d{divisor}"] = replay
            print(name, len(selected), len(panel), replay, flush=True)
            del head
    if any(digest(Path(path)) != checksum for path, checksum in inputs.items()):
        raise ValueError("An input changed before the data scaling comparison finished")
    save(args.output / "report.json", {"models": trained, "replay": comparisons, "wall_seconds": perf_counter() - started,
         "held_pools": len({p for p, _, _ in rows["held"]}), "replay_pools": len(live_pools),
         "hardware": torch.cuda.get_device_name(), "api_attempts": 0, "new_pools": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("design", "output", "label-design", "labels", "source", "runtime"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    run(parser.parse_args())
