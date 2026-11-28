"""Collect paired terminal outcomes under crossed continuation choices for both seats."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read
from ..sim import fingerprint
from . import battle_finalist_data as source, battle_finalist_probe as probe
from .battle_precision_data import screen
from .terminal_gate_audit import digest


STYLES = (0, 1, 2, 3)
REPEATS = 4
MAX_TURN = 5
BASE_BUILD = source.build
BASE_SNAPSHOT = source.snapshot


def method():
    return {"styles": list(STYLES), "draws_each": REPEATS, "max_turn": MAX_TURN,
            "candidate_count_at_most": 3, "max_menus_each_game": 4,
            "matched_seeds": True, "target": "paired win difference before mixing continuation styles"}


class EarlyFrames(source.EffectFrames):
    def accepts(self, turn):
        return turn <= MAX_TURN and super().accepts(turn)


def label(worker, frame, counts, fold):
    turn, seat, actions, search, obs, indices, worlds = frame
    picks = screen(search)
    with patch.object(probe, "STYLES", STYLES):
        setups, groups, weights = probe.scenarios(worlds)
    if len(picks) < 2 or not groups:
        counts["no_eligible_menu"] += 1
        return None
    chosen = [actions[i] for i in picks]
    seeds = probe.draws(setups, "crossed-terminal-continuations-v1", REPEATS)
    trials = [group | seed for group in groups for seed in seeds]
    report = worker.call("action-effect", setups=setups, options=chosen, trials=trials, budget_ms=120_000)
    counts["evaluated_continuations"] += report["pairs"] * len(chosen)
    if reason := report.get("reason"):
        counts[f"effect_{reason}"] += 1
        return None
    table = np.asarray(report["outcomes"], dtype=float)
    if (table.shape != (len(trials), len(chosen), 2)
            or not np.isin(table[..., 0], (0., .5, 1.)).all()
            or not np.isfinite(table[..., 1]).all() or np.any(np.abs(table[..., 1]) > 1.)):
        raise ValueError("The crossed terminal menu is incomplete")
    counts["usable_continuations"] += report["pairs"] * len(chosen)
    counts["labeled_frames"] += 1
    counts["labeled_options"] += len(chosen)
    return {"turn": turn, "seat": seat, "obs": obs.tolist(), "indices": [indices[i] for i in picks],
            "actions": chosen, "search": search[:, picks].tolist(), "worlds": [setup["lineups"] for setup in setups],
            "groups": groups, "weights": weights.tolist(), "seeds": seeds,
            "values": table.reshape(len(groups), REPEATS, len(chosen), 2).tolist()}


def build(roots, cards, args, spec):
    from . import battle_action_effect_data

    with patch.object(source, "EffectFrames", EarlyFrames), patch.object(battle_action_effect_data, "label", label):
        return BASE_BUILD(roots, cards, args, spec)


def snapshot(args, spec, cards, count):
    locations = (Path(__file__), args.design, Path(probe.__file__),
                 Path(__file__).with_name("battle_precision_data.py"))
    return BASE_SNAPSHOT(args, spec, cards, count) | {"crossed_labels": {
        "method": method(), "files": {str(path): digest(path) for path in locations}}}


def run(args):
    design = read(args.design)
    settings = design["panels"][args.panel]
    cards = read(CATALOG)
    args.fold, args.opponent, args.seed, args.pools, args.workers = (
        settings[key] for key in ("fold", "opponent", "seed", "pairs", "workers"))
    records = pools_for(cards, range(args.seed, args.seed + args.pools))
    if (args.fold not in ("train", "held") or args.opponent not in source.OPPONENTS
            or design["method"] != method() or design["api_attempts"]
            or fingerprint(list(records.values())) != settings["planned_pool_sha256"]):
        raise ValueError("Use the registered opponent, crossed styles and fresh pool draw")
    args.output = args.design.parent / args.panel
    args.prior_workspace.append(Path("../../archive/registry"))
    args.action_effect = True
    args.paired_probe = args.crossed_replies = args.precision = args.precision_terminal_only = False
    with patch.multiple(source, build=build, snapshot=snapshot):
        source.run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "ace-trainer", "quicksilver", "source", "runtime"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("abra-source", "parser-source", "parser-runtime", "lab-source", "lab-runtime"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--prior-workspace", action="append", type=Path, default=[])
    run(parser.parse_args())
