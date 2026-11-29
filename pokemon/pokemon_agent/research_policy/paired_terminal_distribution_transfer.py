"""Evaluate fixed paired-outcome weights on separately collected real finalist menus."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_leaf import CATALOG
from ..draft_league import read, save
from . import live_finalist_value_scale as source
from .live_finalist_fit import fold
from .paired_terminal_distribution import SUPPORT, PairedDistribution, predict
from .pikapro_entities import EntityPolicy
from .pikapro_portable import native
from .pikapro_selfplay import shared_actions
from .terminal_gate_audit import digest


def prepare(args, cards):
    package, rl, wheel = native(args.source, args.runtime)
    legal = shared_actions(package.ActionSpace("gen9vgc"))
    labels, pools, inputs, label_report = fold(args.labels, args.label_design, "held")
    rows, counts = source.menus(args, cards, rl, legal, labels, inputs)
    if len(rows) + counts["native_projection_miss"] != label_report["counts"]["labeled_frames"]:
        raise ValueError("Some registered real finalist menus are unaccounted for")
    values = {(item["root"], game["actor"], row["round"]): row["x"][:, :2]
              for item in labels for game in item["games"] for row in game["rows"]}
    obs, actions = source.tensors(rows)
    margins = np.zeros((*actions.shape, 2), dtype=np.float32)
    for i, row in enumerate(rows):
        prior = values[row["pool"], row["seat"], row["round"]]
        if len(prior) + 1 != len(row["indices"]):
            raise ValueError("Search margins and finalist actions have different orders")
        margins[i, 1:len(prior)+1] = prior
    return rows, pools, inputs, counts, legal.tolist(), wheel["sha256"], obs, actions, torch.from_numpy(margins)


def distinct(pools, registration, design):
    held = set(pools.values())
    for path in design["effect_panels"]:
        other = read(Path(path) / "registration.json")["pools"]
        if held.intersection(other.values()):
            raise ValueError("The current final menus were used to train or assess the paired distribution")
    traces = read(Path(design["trajectories"]) / "registration.json")["pools"]
    if held.intersection(traces.values()) or registration["new_pools"]:
        raise ValueError("The trajectory inputs and live menu states must be distinct")


def load_weights(path, allowed, device):
    config = read(path.parent / "config.json")
    if config["action_indices"] != allowed:
        raise ValueError("Legal joint action ordering disagrees with the checkpoint")
    model = PairedDistribution(EntityPolicy(**config["network"]))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device)


def run(args):
    if args.output.exists():
        raise ValueError("Use a new live menu inference report")
    torch.set_num_threads(1)
    tf = read(args.training / "report.json")
    registration = read(args.training / "registration.json")
    train_design = read(args.train_design)
    if registration["inputs"].get(str(args.train_design)) != digest(args.train_design):
        raise ValueError("The paired distribution fit differs from the locked design")
    time0 = perf_counter()
    rows, pools, inputs, counts, allowed, wheel, obs, actions, margins = prepare(args, read(CATALOG))
    distinct(pools, registration, train_design)
    files = (Path(__file__), args.training / "report.json", args.training / "registration.json", args.train_design)
    inputs.update({str(path): digest(path) for path in files})
    args_ = [x.to(args.device) for x in (obs, actions, margins)]
    results = {}
    for name, info in tf["models"].items():
        checkpoint = args.training / name / "selected.pt"
        config = checkpoint.parent / "config.json"
        sha = digest(checkpoint)
        if sha != info["sha256"]:
            raise ValueError("A saved distribution head or body changed before inference")
        inputs.update({str(checkpoint): sha, str(config): digest(config)})
        model = load_weights(checkpoint, allowed, args.device)
        elapsed = perf_counter()
        distribution = predict(model, *args_).cpu().numpy()
        wall = perf_counter() - elapsed
        expected = distribution @ np.asarray(SUPPORT)
        failure = distribution[..., :2].sum(-1)
        stats = {}
        for kind, score in (("mean", expected), ("risk_adjusted", expected - .10 * failure)):
            anchored = np.pad(score, ((0, 0), (1, 0)))
            stats[kind] = source.measure(rows, pools, anchored, margin=.04)
        results[name] = {"model": info["parameters"], "scoring_seconds": wall, "effects": stats}
        print(name, stats, flush=True)
        del model
    if any(digest(Path(path)) != sha for path, sha in inputs.items()):
        raise ValueError("An inference source was modified")
    save(args.output, {"inputs": inputs, "models": results, "pools": len(pools), "games": 2 * len(pools),
         "projection": dict(counts), "wall_seconds": perf_counter() - time0, "api_attempts": 0,
         "wheel_sha256": wheel, "scope": "simulated action effect on separate previously registered real positions"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "train-design", "label-design", "labels", "source", "runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    run(parser.parse_args())
