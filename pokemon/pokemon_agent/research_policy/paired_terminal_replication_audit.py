"""Audit the independent replication without pooling its pilot results."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..draft_leaf import CATALOG
from ..draft_league import read, save
from . import paired_terminal_distribution_qualification_audit as scoring
from . import paired_terminal_replication as trial
from .terminal_gate_audit import digest


CONTRASTS = {name: {trial.ACTIVE: 1, name: -1} for name in ("frozen", trial.SHADOW)}


def run(args):
    design = read(args.design)
    if (args.output.exists() or design["arms"] != trial.ARMS or design["max_api_attempts"]
            or design["acceptance_pools"] or design["method"] != trial.pilot.method()
            or design["gate"]["positive_lower_ci95"] is not True):
        raise ValueError("Read a registered development replication into a fresh audit")
    cards, rng = read(CATALOG), np.random.default_rng(58191)
    groups, matrices, seen = {}, [], set()
    with patch.multiple(scoring, ARMS=trial.ARMS, COMPARISONS=CONTRASTS):
        for name, panel in design["groups"].items():
            case, wins = scoring.summarize(args.design.parent / name, args.design, panel, cards, seen)
            case["paired_gain"] = scoring.comparisons([wins], rng)
            groups[name] = case
            matrices.append(wins)
        paired = scoring.comparisons(matrices, rng)
    total = np.concatenate(matrices)
    n = len(seen)
    samples = sum(
        wins[rng.integers(0, len(wins), (12000, len(wins)))].sum(1) for wins in matrices
    ) / (2 * n)
    counts, traces = Counter(), Counter()
    for group in groups.values():
        arm = group["arms"][trial.ACTIVE]
        counts.update(arm["counts"])
        traces.update(arm["first_trace"])
    threshold = design["gate"]
    gate = {
        "positive_lower_ci95": all(row["paired_ci95"][0] > 0 for row in paired.values()),
        "opponent_floor": all(result["gain"] >= threshold["each_opponent_minimum_gain"]
                              for group in groups.values() for result in group["paired_gain"].values()),
        "minimum_applied_games": counts["changed"] >= threshold["minimum_applied_games"],
    }
    pooled_arms = {arm: {"wins": int(total[:, i].sum()), "games": 2 * n,
                         "stratified_pool_ci95": np.quantile(samples[:, i], [.025, .975]).tolist()}
                   for i, arm in enumerate(trial.ARMS)}
    extra = {}
    for comparison in CONTRASTS:
        # Separate only the games with an actual outcome difference. These are diagnostic counts.
        difference = {"changed_wins_swung": 0, "unchanged_wins_swung": 0}
        for name, panel in design["groups"].items():
            rival = panel["opponent"]
            records = read(args.design.parent / name / "matches.json")["records"]
            for root, case in records[trial.ACTIVE].items():
                other = {game["actor"]: game for game in records[comparison][root][rival]}
                for game in case[rival]:
                    seat = game["actor"]
                    key = "changed_wins_swung" if game["distribution_metrics"].get("changed") else "unchanged_wins_swung"
                    difference[key] += int(game["winner"] == seat) - int(other[seat]["winner"] == seat)
        extra[comparison] = difference
    result = {"groups": groups, "pooled_arms": pooled_arms, "pooled_paired_gain": paired,
              "wins_swung_by_intervention": extra, "active_metrics": dict(counts), "active_first_trace": dict(traces),
              "gate": gate, "qualified": all(gate.values()), "registered_pools": n, "full_matches": int(total.size * 2),
              "final_blind_matches": 0, "api_attempts": 0, "design_sha256": digest(args.design)}
    save(args.output, result)
    print(pooled_arms, paired, gate, extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
