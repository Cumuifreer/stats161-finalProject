"""Audit pool-paired outcomes, model authority and time on the two-size qualification."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE
from ..paired_stats import exact_cluster_interval
from ..sim import SEATS, fingerprint
from .battle_finalist_audit import check_match
from .live_finalist_prior_audit import trace_difference
from .paired_terminal_distribution_qualification import ARMS, MODELS, method
from .terminal_gate_audit import digest


COMPARISONS = {f"{size}-active versus {control}": {f"{size}-active": 1, control: -1}
               for size in MODELS for control in ("frozen", f"{size}-shadow")}
COMPARISONS.update({"100m active versus 12m active": {"100m-active": 1, "12m-active": -1},
                    "100m versus 12m, adjusted by each shadow": {"100m-active": 1, "100m-shadow": -1,
                                                                  "12m-active": -1, "12m-shadow": 1}})


def summarize(folder, design, panel, cards, seen):
    paths = [folder / "registration.json", folder / "matches.json"]
    registration, matches = map(read, paths)
    pools = pools_for(cards, range(panel["seed"], panel["seed"] + panel["pairs"]))
    registered = registration["frozen"]
    runtime = registered["distribution_qualification"]
    if (matches["pools"] != pools or registration["pools"] != pools or not seen.isdisjoint(pools.values())
            or fingerprint(list(pools.values())) != panel["pool_order_sha256"]
            or registered["opponents"] != [panel["opponent"]] or registered["arms"] != ARMS
            or runtime["method"] != method() or registration["max_api_attempts"]
            or runtime["inputs"].get(str(design)) != digest(design)
            or any(digest(Path(path)) != sha for path, sha in runtime["inputs"].items())):
        raise ValueError(f"The {folder.name} results do not match the preregistered study")
    seen.update(pools.values())
    data, rival = matches["records"], panel["opponent"]
    if list(data) != ARMS or any(records.keys() != pools.keys() for records in data.values()):
        raise ValueError("Qualification omitted an arm or a pool")
    wins = np.zeros((len(pools), len(ARMS)), dtype=int)
    stats = {}
    for index, arm in enumerate(ARMS):
        clocks, diagnostics, traces = [], Counter(), Counter()
        for i, root in enumerate(pools):
            anchor = {g["actor"]: g for g in data["frozen"][root][rival]}
            pair = data[arm][root][rival]
            if len(pair) != 2 or {g["actor"] for g in pair} != set(SEATS):
                raise ValueError("Each pool must cover the two actor seats")
            for game in pair:
                seat = game["actor"]
                check_match(anchor[seat], game)
                if game["candidate_api"]:
                    raise ValueError("A qualification game used a remote provider")
                metrics = game.get("distribution_metrics", {})
                changed, proposed = metrics.get("changed", 0), metrics.get("proposed", 0)
                if proposed not in (0, 1) or changed != (proposed if arm.endswith("-active") else 0):
                    raise ValueError("An arm exceeded its registered authority")
                wins[i, index] += game["winner"] == seat
                clocks.extend(game["clocks"][seat][BATTLE])
                diagnostics.update(metrics)
                if arm.endswith("-active"):
                    control = next(g for g in data[arm.replace("-active", "-shadow")][root][rival] if g["actor"] == seat)
                    kind = trace_difference(control, game)
                    traces[kind] += 1
                    if changed:
                        traces[f"changed_first_{kind}"] += 1
                        traces["changed_net_wins"] += int(game["winner"] == seat) - int(control["winner"] == seat)
        scored = wins[:, index].tolist()
        stats[arm] = {"wins": sum(scored), "games": 2 * len(pools),
                      "conservative_pool_ci95": exact_cluster_interval(scored),
                      "battle_p95_ms": float(np.quantile(clocks, .95)),
                      "battle_max_ms": max(clocks), "counts": dict(diagnostics), "first_trace": dict(traces)}
    return {"opponent": rival, "arms": stats, "wall_seconds": matches["wall_seconds"],
            "inputs": {str(path): digest(path) for path in paths}}, wins


def comparisons(wins, rng):
    # The rebalance preserves each opponent's pool count and both seats of every block.
    vectors = {name: np.array([coefficients.get(arm, 0) for arm in ARMS])
               for name, coefficients in COMPARISONS.items()}
    n = sum(len(group) for group in wins)
    totals = sum(group.sum(0) for group in wins)
    draws = sum(group[rng.integers(0, len(group), (12000, len(group)))].sum(1) for group in wins)
    return {name: {"gain": float(totals @ vector / (2 * n)),
                   "paired_ci95": np.quantile(draws @ vector / (2 * n), [.025, .975]).tolist()}
            for name, vector in vectors.items()}


def run(args):
    plan, cards = read(args.design), read(CATALOG)
    if args.output.exists() or plan["arms"] != ARMS or plan["method"] != method() or plan["max_api_attempts"]:
        raise ValueError("Use a fresh audit output on the matching zero-API qualification")
    seen, results, pools = set(), {}, []
    rng = np.random.default_rng(57191)
    for name, panel in plan["groups"].items():
        stats, wins = summarize(args.design.parent / name, args.design, panel, cards, seen)
        stats["comparisons"] = comparisons([wins], rng)
        pools.append(wins)
        results[name] = stats
    total = np.concatenate(pools)
    pooled = comparisons(pools, rng)
    arms = {arm: {"wins": int(total[:, i].sum()), "games": 2 * len(seen),
                  "pool_bootstrap_ci95": mean_ci((total[:, i] / 2).tolist())}
            for i, arm in enumerate(ARMS)}
    gate = {}
    for size in MODELS:
        names = [f"{size}-active versus {control}" for control in ("frozen", f"{size}-shadow")]
        gate[size] = {"positive_lower_ci95": all(pooled[key]["paired_ci95"][0] > 0 for key in names),
                      "no_opponent_loses_more_than_ten_points": all(
                          group["comparisons"][key]["gain"] >= -.10 for group in results.values() for key in names)}
        gate[size]["qualified"] = all(gate[size].values())
    save(args.output, {"groups": results, "pooled_arms": arms, "pooled_comparisons": pooled, "gate": gate,
         "registered_pools": len(seen), "full_matches": int(total.size * 2),
         "final_blind_matches": 0, "api_attempts": 0})
    print(arms, pooled, gate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
