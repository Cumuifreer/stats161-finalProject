"""Audit matched full games for the parallel confirmation experiment."""

import argparse
from collections import Counter
from pathlib import Path

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..paired_stats import exact_cluster_interval
from .battle_finalist_audit import aggregate, judge
from .reply_guard_fixed_setup import PARALLEL_ARM, PARALLEL_SHADOW
from .terminal_gate_audit import digest


def run(args):
    design = read(args.design)
    names = [name for name in design["groups"] if ("-smoke-" in name) == args.smoke]
    arms = design["arms"]
    scope = {name: judge(args.design.parent / name, design) for name in names}
    folders = [args.design.parent / name for name in names]
    locked = {str(args.design): digest(args.design)}
    seen, results = set(), {arm: [] for arm in arms}
    metrics = {arm: Counter() for arm in arms}
    for folder in folders:
        registration, matches = (folder / key for key in ("registration.json", "matches.json"))
        locked.update({str(path): digest(path) for path in (registration, matches)})
        match = read(matches)
        registered = read(registration)
        lock = registered["frozen"]["battle_parallel_precision"]
        setup_source = (folder / "source" / "reply_guard_fixed_setup.py.txt" if args.smoke
                        else Path(__file__).with_name("reply_guard_fixed_setup.py"))
        if (match["pools"] != registered["pools"] or not seen.isdisjoint(match["pools"].values())
                or digest(setup_source) != registered["frozen"]["fixed_setup_source_sha256"]
                or (not args.smoke and lock.get("worker_pool_isolation") != "one independent pool per game")
                or not all(digest(Path(path)) == sha for path, sha in lock["files"].items())):
            raise RuntimeError("An experimental lock changed or a development pool was repeated")
        seen.update(match["pools"].values())
        for arm in arms:
            for pool in match["records"][arm].values():
                for games in pool.values():
                    results[arm].append(sum(game["winner"] == game["actor"] for game in games))
                    for game in games:
                        metrics[arm].update(game.get("finalist_metrics", {}))
    if metrics[PARALLEL_SHADOW]["changed"] or any(metrics["frozen"].values()):
        raise RuntimeError("A comparison control was allowed to execute the confirmation")
    if metrics[PARALLEL_ARM]["changed"] > metrics[PARALLEL_ARM]["parallel_supports"]:
        raise RuntimeError("A candidate executed an unconfirmed action")
    aggregate_rows = aggregate(folders, arms)
    for arm, summary in aggregate_rows.items():
        summary["paired_ci95"] = mean_ci([n / 2 for n in results[arm]])
        summary["exact_cluster_95"] = exact_cluster_interval(results[arm])
        summary["metrics"] = dict(metrics[arm])
    candidate = aggregate_rows[PARALLEL_ARM]
    delta = candidate[f"vs_{PARALLEL_SHADOW}"]
    policy_gate = design["gate"]
    against = [row["comparisons"][f"{PARALLEL_ARM} vs {PARALLEL_SHADOW}"]["gain"]
               for group in scope.values() for row in group["opponents"].values()]
    checks = {} if args.smoke else {
        "exposure": metrics[PARALLEL_ARM]["changed"] >= policy_gate["minimum_actual_changes"],
        "effect": 100 * delta["gain"] >= policy_gate["minimum_mean_gain_pp"],
        "paired_lower_positive": delta["paired_ci95"][0] > 0.,
        "opponent_floor": 100 * min(against) >= -policy_gate["maximum_opponent_regression_pp"],
    }
    save(args.output, {"scope": scope, "pooled": aggregate_rows, "stage": "smoke" if args.smoke else "development",
         "inputs": locked, "planned_games": sum(2 * design["groups"][name]["pairs"] * len(arms) for name in names),
         "gate": checks, "qualified": bool(checks) and all(checks.values()), "new_blind_pools": 0, "api_attempts": 0})
    print({arm: (report["wins"], report["games"], report["metrics"].get("changed", 0))
           for arm, report in aggregate_rows.items()}, "delta", delta, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
