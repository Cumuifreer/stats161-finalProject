"""Audit crossed and pooled heads in matched full games on new card pools."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..draft_leaf import CATALOG
from ..draft_league import read, save
from . import crossed_terminal_matches as trial
from . import paired_terminal_distribution_qualification_audit as stats
from .terminal_gate_audit import digest


CONTRASTS = {f"{name} vs {control}": {f"{name}-active": 1, control: -1}
             for name in trial.MODELS for control in ("frozen", f"{name}-shadow")}
CONTRASTS.update({"crossed vs pooled": {"crossed-active": 1, "pooled-active": -1},
                  "crossed vs pooled, adjusted by each shadow": {"crossed-active": 1, "crossed-shadow": -1,
                                                                  "pooled-active": -1, "pooled-shadow": 1}})


def changed_outcomes(study, groups):
    details = {}
    for group, panel in groups.items():
        rival = panel["opponent"]
        records = read(study / group / "matches.json")["records"]
        by_arm = {}
        for model in trial.MODELS:
            active, shadow = f"{model}-active", f"{model}-shadow"
            difference = {}
            for control in ("frozen", shadow):
                swings = Counter()
                for root, block in records[active].items():
                    refs = {game["actor"]: game for game in records[control][root][rival]}
                    for game in block[rival]:
                        seat = game["actor"]
                        net = int(game["winner"] == seat) - int(refs[seat]["winner"] == seat)
                        action = "changed" if game["distribution_metrics"].get("changed") else "unchanged"
                        swings[f"{action}_net_wins"] += net
                        swings[f"{action}_games_with_different_winner"] += bool(net)
                difference[control] = dict(swings)
            by_arm[active] = difference
        details[group] = by_arm
    return details


def run(args):
    design = read(args.design)
    if (args.output.exists() or design["arms"] != trial.ARMS or design["method"] != trial.common.method()
            or design["max_api_attempts"] or not design["gate"]["positive_lower_ci95_vs_frozen_and_own_shadow"]):
        raise ValueError("Use the locked zero-API development qualification")
    cards, rng = read(CATALOG), np.random.default_rng(59114)
    groups, matrices, seen = {}, [], set()
    with patch.multiple(stats, ARMS=trial.ARMS, COMPARISONS=CONTRASTS):
        for name, panel in design["groups"].items():
            case, wins = stats.summarize(args.design.parent / name, args.design, panel, cards, seen)
            case["paired_gain"] = stats.comparisons([wins], rng)
            groups[name] = case
            matrices.append(wins)
        paired = stats.comparisons(matrices, rng)
    n = 2 * len(seen)
    total = sum(row.sum(0) for row in matrices)
    samples = sum(pool[rng.integers(0, len(pool), (12000, len(pool)))].sum(1) for pool in matrices) / n
    pooled = {name: {"wins": int(total[i]), "games": n,
                     "stratified_pool_ci95": np.quantile(samples[:, i], [.025, .975]).tolist()}
              for i, name in enumerate(trial.ARMS)}
    profile = {arm: {"counts": {}, "first_trace": {}} for arm in ("pooled-active", "crossed-active")}
    for arm in profile:
        counts, trace = Counter(), Counter()
        for row in groups.values():
            counts.update(row["arms"][arm]["counts"])
            trace.update(row["arms"][arm]["first_trace"])
        profile[arm] = {"counts": dict(counts), "first_trace": dict(trace)}
    gate = design["gate"]
    keys = ("crossed vs frozen", "crossed vs crossed-shadow")
    qualified = {"both_interval_lower_bounds": all(paired[key]["paired_ci95"][0] > 0 for key in keys),
                 "no_major_rival_regression": all(case["paired_gain"][key]["gain"] >= gate["per_opponent_point_floor"]
                                                  for case in groups.values() for key in keys),
                 "minimum_changed_games": profile["crossed-active"]["counts"].get("changed", 0) >= gate["minimum_changed_games"]}
    save(args.output, {"groups": groups, "pooled_arms": pooled, "pooled_paired_gain": paired, "executed": profile,
         "winner_changes": changed_outcomes(args.design.parent, design["groups"]),
         "gate": qualified, "qualified": all(qualified.values()), "full_matches": n * len(trial.ARMS),
         "pools": len(seen), "final_blind_matches": 0, "api_attempts": 0, "design_sha256": digest(args.design)})
    print(pooled, paired, qualified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
