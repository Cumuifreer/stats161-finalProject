"""Measure reviewed external policies against fast local controls on fresh paired pools."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from time import perf_counter

from ..battle_league import configure_torch
from ..blind85 import used_pools
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, ident
from ..joint import JointPolicy
from ..sim import SEATS, Showdown, play_game
from ..tactics import load_card_profiles, tactical
from .abra_opponent import ABRA, AbraCourse, AbraEngine
from .champteams_opponent import ArenaEngine, ChampTeamsCourse, load_observer
from .ezpe_opponent import RUNTIME as EZPE_RUNTIME, EzpeCourse
from .external_matches import CHAMPTEAMS, EZPE, SHOWDOWN_BRAIN, VGC_BENCH, reviewed_actor, source_lock
from . import champions_lab_opponent, nidozo_opponent
from .showdown_brain_opponent import ShowdownBrainCourse, load_policy
from .vgc_bench_opponent import VgcBenchCourse


def evaluate(args, cards, roots):
    profiles = load_card_profiles(cards)
    public = {ident(card["species"]): card for card in cards}
    records = {}
    with ExitStack() as stack:
        engine = stack.enter_context(Showdown())
        if args.opponent == ABRA:
            abra = stack.enter_context(AbraEngine(args.source))
            factory = lambda: AbraCourse(abra, args.parser_source, args.parser_runtime, cards, profiles)
        elif args.opponent == nidozo_opponent.NAME:
            mod = nidozo_opponent.adviser(args.runtime, args.parser_runtime)
            factory = lambda: nidozo_opponent.NidozoCourse(mod, args.parser_source, args.parser_runtime, profiles)
        elif args.opponent in (CHAMPTEAMS, EZPE, *champions_lab_opponent.NAMES):
            translator, rebuild = load_observer(args.quicksilver, args.ace_trainer)
            if args.opponent == EZPE:
                arena = stack.enter_context(ArenaEngine(args.runtime, args.quicksilver, bridge=EZPE_RUNTIME))
                factory = lambda: EzpeCourse(arena, translator, rebuild, cards, profiles)
            elif args.opponent in champions_lab_opponent.NAMES:
                arena = stack.enter_context(ArenaEngine(args.runtime, args.quicksilver, bridge=champions_lab_opponent.BRIDGE))
                factory = lambda: champions_lab_opponent.ChampionsLabCourse(arena, translator, rebuild, cards, profiles, args.opponent)
            else:
                arena = stack.enter_context(ArenaEngine(args.runtime, args.quicksilver))
                factory = lambda: ChampTeamsCourse(arena, translator, rebuild, cards, profiles)
        elif args.opponent == SHOWDOWN_BRAIN:
            components = load_policy(args.source, args.runtime, args.parser_runtime)
            factory = lambda: ShowdownBrainCourse(components, args.parser_source, args.parser_runtime, profiles)
        else:
            actor = reviewed_actor(args.source / "bc-100.zip")
            factory = lambda: VgcBenchCourse(actor, args.source, args.runtime, profiles, public)
        for root in roots:
            block = records.setdefault(root, {})
            for name in args.controls:
                pair = block.setdefault(name, [])
                for seat, other in (SEATS, SEATS[::-1]):
                    target = factory()
                    control = JointPolicy(profiles) if name == "joint" else lambda d: tactical(d, card_profiles=profiles)
                    times = defaultdict(list)
                    winner = play_game(engine, cards, {seat: target, other: control}, root, times)
                    if any(event for series in times.values() for _, _, event in series):
                        raise RuntimeError(f"Clock or legality event in paired pool {root}")
                    pair.append({"actor": seat, "winner": winner, "predictor": dict(target.metrics),
                                 "battle_ms": [ms for phase, ms, _ in times[seat] if phase == BATTLE]})
    return records


def summarize(pairs):
    games = [game for pair in pairs for game in pair]
    rates = [mean(game["actor"] == game["winner"] for game in pair) for pair in pairs]
    timings = sorted(ms for game in games for ms in game["battle_ms"])
    metrics = Counter()
    for game in games:
        metrics.update(game["predictor"])
    return {"wins": sum(game["actor"] == game["winner"] for game in games), "games": len(games),
            "ci95": mean_ci(rates), "p95_ms": timings[int(.95 * len(timings))], "counts": dict(metrics)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponent", choices=(VGC_BENCH, CHAMPTEAMS, EZPE, SHOWDOWN_BRAIN, ABRA, nidozo_opponent.NAME,
                                               *champions_lab_opponent.NAMES), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--quicksilver", type=Path)
    parser.add_argument("--ace-trainer", type=Path)
    parser.add_argument("--parser-source", type=Path)
    parser.add_argument("--parser-runtime", type=Path)
    parser.add_argument("--controls", nargs="+", choices=("joint", "tactical"), default=["joint", "tactical"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.pairs < 2 or len(set(args.controls)) != len(args.controls):
        parser.error("Use a fresh output directory, distinct controls, and at least two paired pools")
    if args.opponent in (CHAMPTEAMS, EZPE, *champions_lab_opponent.NAMES) and (args.quicksilver is None or args.ace_trainer is None):
        parser.error("The opponent needs the reviewed public reconstruction fixtures")
    if args.opponent != ABRA and args.runtime is None:
        parser.error("This opponent needs the reviewed runtime")
    if args.opponent in (SHOWDOWN_BRAIN, ABRA, nidozo_opponent.NAME) and (args.parser_source is None or args.parser_runtime is None):
        parser.error("This opponent needs the reviewed offline parser")
    configure_torch()
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(roots) or any(
            not used_pools(cards, root).isdisjoint(pools.values()) for root in (Path("."), *args.prior_workspace)):
        raise ValueError("External controls need unused card pools")
    if args.opponent == nidozo_opponent.NAME and not args.runtime.exists():
        nidozo_opponent.install(args.source, args.runtime)
    lock = source_lock(args)
    save(args.output / "registration.json", {"opponent": args.opponent, "pools": pools, "controls": args.controls,
         "source": lock})
    started = perf_counter()
    records = evaluate(args, cards, roots)
    if lock != source_lock(args):
        raise RuntimeError("External policy inputs changed")
    report = {name: summarize([group[name] for group in records.values()]) for name in args.controls}
    save(args.output / "matches.json", {"pools": pools, "records": records, "report": report,
         "wall_seconds": perf_counter() - started})
    print(report, flush=True)


if __name__ == "__main__":
    main()
