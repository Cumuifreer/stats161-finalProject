"""Run complete paired games against both released RotomAI VGC actors."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from ..battle_league import configure_torch
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..game import BATTLE
from ..joint import JointPolicy
from ..sim import SEATS, Showdown, play_game
from ..tactics import load_card_profiles, tactical
from . import rotomai_opponent, vgc_bench_observation
from .external_controls import summarize
from .search_selfplay import reserved_pools


def evaluate(roots, cards, args):
    configure_torch()
    profiles = load_card_profiles(cards)
    policies = {arm: rotomai_opponent.load_policy(args.source, args.runtime, args.parser_runtime, arm)
                for arm in rotomai_opponent.WEIGHTS}
    records = {}
    with Showdown() as engine:
        for root in roots:
            group = records.setdefault(root, {})
            for arm, policy in policies.items():
                for control in args.controls:
                    pair = group.setdefault(f"{arm}/{control}", [])
                    for seat, other in (SEATS, SEATS[::-1]):
                        actor = rotomai_opponent.RotomCourse(policy, args.parser_source, args.parser_runtime, profiles)
                        rival = JointPolicy(profiles) if control == "joint" else lambda d: tactical(
                            d, card_profiles=profiles)
                        times = defaultdict(list)
                        winner = play_game(engine, cards, {seat: actor, other: rival}, root, times)
                        if any(event for series in times.values() for _, _, event in series):
                            raise RuntimeError(f"Clock or legality event in RotomAI pool {root}")
                        pair.append({"actor": seat, "winner": winner, "predictor": dict(actor.metrics),
                                     "battle_ms": [ms for phase, ms, _ in times[seat] if phase == BATTLE]})
    return records


def inputs(args):
    source = rotomai_opponent
    return {
        "commit": source.COMMIT, "archive": source.SOURCE_SHA256, "license": "MIT",
        "weights": {arm: source.hash_bytes((args.source / record[0]).read_bytes())
                    for arm, record in source.WEIGHTS.items()},
        "runtime": source.runtime_fingerprints(args.source, args.runtime),
        "parser": vgc_bench_observation.parser_fingerprints(args.parser_source, args.parser_runtime),
        "code": {module.name: source.hash_bytes(module.read_bytes())
                 for module in (Path(__file__), Path(source.__file__), Path(vgc_bench_observation.__file__))},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--parser-source", type=Path, required=True)
    cli.add_argument("--parser-runtime", type=Path, required=True)
    cli.add_argument("--controls", nargs="+", choices=("joint", "tactical"), default=["joint", "tactical"])
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--pairs", type=int, required=True)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--prior-workspace", type=Path, action="append", default=[])
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() or args.pairs < 2 or args.workers < 1 or len(set(args.controls)) != len(args.controls):
        cli.error("Use a fresh output, at least two pools, and distinct controls")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(roots) or not reserved_pools(cards, args.prior_workspace, ()).isdisjoint(
            pools.values()):
        raise ValueError("RotomAI evaluation requires unused pools")
    lock = inputs(args)
    save(args.output / "registration.json", {"pools": pools, "source": lock, "controls": args.controls,
         "draft": "course Tactical", "preview": "RotomAI chart and legal order mapping",
         "battle": "RotomAI encoder and greedy actor, legal Gen 9 course moves"})
    started = perf_counter()
    records = {}
    for block in parallel(evaluate, roots, args.workers, cards, args):
        records.update(block)
    if lock != inputs(args) or set(records) != set(roots):
        raise RuntimeError("RotomAI registration or paired results changed")
    report = {name: summarize([group[name] for group in records.values()])
              for name in records[roots[0]]}
    save(args.output / "matches.json", {"pools": pools, "records": records,
         "wall_seconds": perf_counter() - started, "report": report})
    print({name: (row["wins"], row["games"], row["ci95"]) for name, row in report.items()}, flush=True)


if __name__ == "__main__":
    main()
