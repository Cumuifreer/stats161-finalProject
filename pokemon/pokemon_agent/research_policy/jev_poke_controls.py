"""Calibrate an independent Jev-Poke course adaptation with a capped provider budget."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from os import getenv
from pathlib import Path
from statistics import mean
from time import perf_counter

from ..blind85 import used_pools
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, DRAFT, PREVIEW
from ..joint import JointPolicy
from ..research_ai85.providers import JEV, Service
from ..sim import SEATS, Showdown, play_game
from ..tactics import load_card_profiles, tactical
from .external_controls import summarize
from .jev_poke_opponent import JevPokeCourse, JevPokeEngine, digest, runtime_lock


def evaluate(args, cards, roots, key):
    profiles = load_card_profiles(cards)
    records = {}
    with Showdown() as showdown, JevPokeEngine(args.runtime) as engine:
        for root in roots:
            block = records[root] = {}
            for name in args.controls:
                by_arm = block[name] = {}
                for arm in ("local", "typesafe") if args.calls_per_game else ("local",):
                    pair = by_arm[arm] = []
                    for seat, other in (SEATS, SEATS[::-1]):
                        with ExitStack() as stack:
                            service = None
                            if arm == "typesafe":
                                service = Service(JEV, key, limit=args.calls_per_game)
                                stack.callback(service.close)
                            target = JevPokeCourse(engine, profiles, service, reply_seconds=4.)
                            control = (JointPolicy(profiles) if name == "joint" else
                                       lambda d: tactical(d, card_profiles=profiles))
                            times = defaultdict(list)
                            winner = play_game(showdown, cards, {seat: target, other: control}, root, times)
                            for timings in times.values():
                                phases = [phase for phase, _, _ in timings]
                                if (phases.count(DRAFT) != 6 or phases.count(PREVIEW) != 1 or BATTLE not in phases or
                                        any(event for _, _, event in timings)):
                                    raise RuntimeError(f"Illegal or incomplete game in pool {root}")
                            pair.append({"actor": seat, "winner": winner, "predictor": dict(target.metrics),
                                         "battle_ms": [ms for phase, ms, _ in times[seat] if phase == BATTLE],
                                         "api": service.records if service is not None else []})
            save(args.output / "batches" / f"{root}.json", block)
            print(f"Finished paired pool {root}", flush=True)
    return records


def run(args):
    max_attempts = 2 * args.pairs * len(args.controls) * args.calls_per_game
    if (args.output.exists() or args.pairs < 2 or len(set(args.controls)) != len(args.controls) or
            not 0 <= args.calls_per_game <= 12 or max_attempts > 48):
        raise ValueError("Use fresh output, distinct controls, and at most 48 provider attempts")
    key = getenv("TYPESAFE_API_KEY")
    if max_attempts and not key:
        raise RuntimeError("Set TYPESAFE_API_KEY for the TypeSafe arm")
    cards = read(CATALOG)
    roots = range(args.seed, args.seed + args.pairs)
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(roots) or any(
            not used_pools(cards, root).isdisjoint(pools.values()) for root in (Path("."), *args.prior_workspace)):
        raise ValueError("External controls need unused card pools")
    lock = runtime_lock(args.source, args.runtime)
    source = digest(Path(__file__))
    save(args.output / "registration.json", {"pools": pools, "controls": args.controls, "source": lock,
         "runner_sha256": source, "stage": "development", "max_api_attempts": max_attempts,
         "model": JEV if max_attempts else None, "draft": "course Joint", "reply_seconds": 4.})
    started = perf_counter()
    records = evaluate(args, cards, roots, key)
    if lock != runtime_lock(args.source, args.runtime) or source != digest(Path(__file__)):
        raise RuntimeError("The Jev-Poke study inputs changed")
    report = {}
    for name in args.controls:
        report[name] = rows = {}
        for arm in next(iter(records.values()))[name]:
            pairs = [block[name][arm] for block in records.values()]
            rows[arm] = summarize(pairs)
            calls = [call for pair in pairs for game in pair for call in game["api"]]
            rows[arm]["api"] = {"attempts": len(calls), "responses": sum(c["outcome"] == "response" for c in calls),
                                "measured_usage_usd": sum(c.get("peak_usd", 0.) for c in calls),
                                "total_wait_seconds": sum(c["seconds"] for c in calls)}
        if "typesafe" in rows:
            gains = [mean(game["actor"] == game["winner"] for game in block[name]["typesafe"]) -
                     mean(game["actor"] == game["winner"] for game in block[name]["local"])
                     for block in records.values()]
            rows["gain"] = {"difference": mean(gains), "ci95": mean_ci(gains)}
    save(args.output / "matches.json", {"pools": pools, "records": records, "report": report,
                                       "wall_seconds": perf_counter() - started})
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--controls", nargs="+", choices=("joint", "tactical"), default=["joint", "tactical"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--calls-per-game", type=int, default=0)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
