"""Measure outcome and first-action drift when a Battle shadow never changes a move."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..draft_league import read, save
from ..sim import SEATS
from .battle_finalist_audit import check_match
from .live_finalist_prior_audit import trace_difference
from .terminal_gate_audit import digest


def measure(root, seen):
    design = read(root / "design.json")
    shadows = [arm for arm in design["arms"] if arm.endswith("-shadow")]
    result, inputs = {}, {str(root / "design.json"): digest(root / "design.json")}
    for name, panel in design["groups"].items():
        report = root / name / "matches.json"
        data = read(report)
        pools, records, rival = data["pools"], data["records"], panel["opponent"]
        if not seen.isdisjoint(pools.values()) or not shadows or any(records[arm].keys() != pools.keys()
                                                                    for arm in ["frozen", *shadows]):
            raise ValueError("The drift samples must cover disjoint, complete pool blocks")
        seen.update(pools.values())
        inputs[str(report)] = digest(report)
        blocks, first_diff, winner_first_diff = [], Counter(), Counter()
        for pool in pools:
            base = {g["actor"]: g for g in records["frozen"][pool][rival]}
            if set(base) != set(SEATS):
                raise ValueError("The frozen block must have both seats")
            total = changed = 0
            for arm in shadows:
                pair = records[arm][pool][rival]
                if len(pair) != 2 or {g["actor"] for g in pair} != set(SEATS):
                    raise ValueError("The shadow block must have both seats")
                for game in pair:
                    anchor = base[game["actor"]]
                    check_match(anchor, game)
                    if game["distribution_metrics"].get("changed", 0) or game["candidate_api"]:
                        raise ValueError("Only zero-authority local shadows may enter the drift analysis")
                    first = trace_difference(anchor, game)
                    first_diff[first] += 1
                    total += 1
                    if game["winner"] != anchor["winner"]:
                        changed += 1
                        winner_first_diff[first] += 1
            blocks.append([total, changed])
        result[rival] = (np.asarray(blocks), first_diff, winner_first_diff)
    return result, inputs


def across(blocks):
    rng = np.random.default_rng(60170)
    counts = sum(data.sum(0) for data, _, _ in blocks)
    draws = sum(data[rng.integers(0, len(data), (16000, len(data)))].sum(1) for data, _, _ in blocks)
    first, first_winner = Counter(), Counter()
    for _, action, winner in blocks:
        first.update(action)
        first_winner.update(winner)
    return {"pools": sum(len(data) for data, _, _ in blocks), "pairwise_comparisons": int(counts[0]),
            "winner_changed": int(counts[1]), "winner_drift_rate": float(counts[1] / counts[0]),
            "stratified_pool_ci95": np.quantile(draws[:, 1] / draws[:, 0], [.025, .975]).tolist(),
            "first_trace_difference": dict(first), "winner_changed_first_trace_difference": dict(first_winner)}


def run(args):
    seen, cohorts, inputs, reports = set(), defaultdict(list), {}, {}
    for root in args.studies:
        cases, files = measure(root, seen)
        inputs.update(files)
        reports[root.name] = {}
        for rival, summary in cases.items():
            cohorts[rival].append(summary)
            reports[root.name][rival] = across([summary])
    summary = {rival: across(groups) for rival, groups in cohorts.items()}
    if any(digest(Path(path)) != sha for path, sha in inputs.items()):
        raise RuntimeError("A prior match input changed")
    save(args.output, {"opponents": summary, "studies": reports, "inputs": inputs, "unique_pools": len(seen),
         "scope": "historical matched zero-authority shadows, exploratory drift rather than a timer attribution",
         "api_attempts": 0, "new_games": 0})
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
