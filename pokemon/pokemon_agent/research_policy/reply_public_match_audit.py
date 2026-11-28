"""Audit the valid, matched full-game comparison of the calibrated reply prior."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE
from ..paired_stats import exact_cluster_interval
from ..sim import SEATS
from .battle_finalist_audit import aggregate, check_match
from .reply_guard_fixed_setup import PUBLIC_REPLY_ARM, PUBLIC_REPLY_SHADOW
from .terminal_gate_audit import digest


def tally(games, *, arm):
    counts = Counter()
    maximum = 0
    for game in games:
        values = game.get("public_reply_metrics", {})
        maximum = max(maximum, values.get("maximum_review_us", 0))
        counts.update({key: value for key, value in values.items() if key != "maximum_review_us"})
    if arm == PUBLIC_REPLY_ARM:
        if counts["applied_distribution"] != counts["supported"]:
            raise ValueError("The active reply prior did not execute its validated distributions")
    elif counts["applied_distribution"]:
        raise ValueError("A reference arm changed its reply prior")
    return dict(counts) | {"maximum_review_ms": maximum / 1000}


def first_divergence(shadow, active):
    before, after = shadow["trace"], active["trace"]
    if not before or not after:
        return {"kind": "uncaptured"}
    for left, right in zip(before, after):
        if left == right:
            continue
        visible_left = {key: value for key, value in left.items() if key != "action"}
        visible_right = {key: value for key, value in right.items() if key != "action"}
        if visible_left != visible_right:
            return {"kind": "visible_state_first", "turn": right["turn"]}
        return {"kind": "actor_first" if right["seat"] == active["actor"] else "rival_first",
                "turn": right["turn"], "actor": active["actor"], "from": left["action"], "to": right["action"]}
    return {"kind": "identical" if len(before) == len(after) else "trace_length_first"}


def run(args):
    design = read(args.design)
    arms = design["arms"]
    if args.output.exists() or arms != ["frozen", PUBLIC_REPLY_SHADOW, PUBLIC_REPLY_ARM]:
        raise ValueError("The paired reply audit requires the registered three arms and fresh output")
    cards, folders, report, seen = read(CATALOG), [], {}, set()
    inputs = {str(args.design): digest(args.design)}
    trace_details = []
    all_games = {arm: [] for arm in arms}
    start = perf_counter()
    for group in design["groups"]:
        folder = args.design.parent / group["dir"]
        folders.append(folder)
        registration, matches = (folder / key for key in ("registration.json", "matches.json"))
        reg, match = read(registration), read(matches)
        lock = reg["frozen"]["public_reply_study"]
        pools = pools_for(cards, range(group["seed"], group["seed"] + group["pairs"]))
        if (match["pools"] != pools or reg["pools"] != pools or not seen.isdisjoint(pools.values())
                or reg["frozen"]["opponents"] != group["opponents"] or list(match["records"]) != arms
                or digest(Path(__file__).with_name("reply_guard_fixed_setup.py"))
                    != reg["frozen"]["fixed_setup_source_sha256"]
                or not lock["shadow_preserves_reply"]
                or any(digest(Path(path)) != sha for path, sha in lock["inputs"].items())):
            raise ValueError("A full-match result diverges from its registered inputs")
        inputs.update({str(path): digest(path) for path in (registration, matches)})
        seen.update(pools.values())
        rival, = group["opponents"]
        report[rival] = {}
        by_arm = {}
        for arm in arms:
            records = match["records"][arm]
            if records.keys() != pools.keys():
                raise ValueError("The comparison omitted a match block")
            wins, times, games = [], [], []
            for root, block in records.items():
                if set(block) != {rival} or len(block[rival]) != len(SEATS) or {
                        game["actor"] for game in block[rival]} != set(SEATS):
                    raise ValueError("A match block did not cover both seat assignments")
                frozen = {game["actor"]: game for game in match["records"]["frozen"][root][rival]}
                for game in block[rival]:
                    actor = game["actor"]
                    check_match(frozen[actor], game)
                    times.extend(game["clocks"][actor][BATTLE])
                wins.append(sum(game["winner"] == game["actor"] for game in block[rival]))
                games.extend(block[rival])
            report[rival][arm] = {"wins": sum(wins), "games": len(games), "battle_p95_ms": float(np.quantile(times, .95)),
                                  "ci95": mean_ci([win / 2 for win in wins]),
                                  "exact_cluster_ci95": exact_cluster_interval(wins), "metrics": tally(games, arm=arm)}
            by_arm[arm] = wins
            all_games[arm].extend(games)
        for control in ("frozen", PUBLIC_REPLY_SHADOW):
            deltas = [(a - b) / 2. for a, b in zip(by_arm[PUBLIC_REPLY_ARM], by_arm[control], strict=True)]
            report[rival][PUBLIC_REPLY_ARM][f"vs_{control}"] = {"gain": sum(deltas) / len(deltas), "ci95": mean_ci(deltas)}
        for root in pools:
            reference = {game["actor"]: game for game in match["records"][PUBLIC_REPLY_SHADOW][root][rival]}
            for game in match["records"][PUBLIC_REPLY_ARM][root][rival]:
                difference = first_divergence(reference[game["actor"]], game)
                trace_details.append({"rival": rival, "root": root, "seat": game["actor"], **difference})
    pooled = aggregate(folders, arms)
    for arm, row in pooled.items():
        counts = [sum(game["winner"] == game["actor"] for game in all_games[arm][i:i+2])
                  for i in range(0, len(all_games[arm]), 2)]
        row.update(ci95=mean_ci([win / 2 for win in counts]), exact_cluster_ci95=exact_cluster_interval(counts),
                   metrics=tally(all_games[arm], arm=arm))
    save(args.output, {"scope": "development calibration", "inputs": inputs, "opponents": report, "pooled": pooled,
                        "full_games": sum(len(games) for games in all_games.values()), "pool_count": len(seen),
                        "trace_first_differences": trace_details,
                        "trace_counts": dict(Counter(item["kind"] for item in trace_details)),
                        "wall_seconds_audit": perf_counter() - start, "new_acceptance_pools": 0, "api_attempts": 0})
    print([(arm, row["wins"], row["games"]) for arm, row in pooled.items()], pooled[PUBLIC_REPLY_ARM])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
