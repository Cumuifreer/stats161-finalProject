"""Measure paired terminal outcomes after legal forced replacements."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from ..battle_league import configure_torch
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..forced_position import replacement
from ..game import BATTLE, PREVIEW
from ..joint import JointPolicy
from ..sim import FORMAT, SEATS, Showdown
from ..tactics import SLOTS, load_card_profiles
from .terminal_gate_audit import digest
from .terminal_panel import views
from .terminal_replay import compare, development_games


def collect(games, cards, draws):
    configure_torch()
    catalog = {card["card_id"]: card for card in cards}
    profiles = load_card_profiles(cards, with_sets=True)
    cases, counts = [], Counter()
    with Showdown(counterfactual_labels=True) as engine:
        for _, root, _, rival, game in games:
            actor = game["actor"]
            rng = Random(f"forced-replacement-v1/{root}/{actor}/{rival}")
            policies = {seat: JointPolicy(profiles) for seat in SEATS}
            rosters = {seat: [catalog[card] for card in game["roster"][seat]] for seat in SEATS}
            reply = engine.call("start", format=FORMAT, rosters=rosters, seed=game["battle_seed"])
            trace = iter(game["trace"])
            for _ in range(500):
                if reply["ended"]:
                    break
                for seat, (decision, _) in views(reply).items():
                    policy = policies[seat]
                    policy.observe(decision)
                    if decision.phase == PREVIEW:
                        action = decision.validate(game["lineups"][seat])
                    else:
                        row = next(trace)
                        if (decision.phase, seat, decision.observation["turn"]) != (BATTLE, row["seat"], row["turn"]):
                            raise ValueError("Recorded decision diverged during forced-switch reanalysis")
                        action = decision.validate(row["action"])
                        if (seat == actor and len(decision.actions) > 1
                            and all(a[slot]["type"] != "move" for a in decision.actions for slot in SLOTS)):
                            proposal = replacement(decision, action, profiles)
                            if proposal != action:
                                seed = [tuple(rng.randrange(65536) for _ in range(4)) for _ in range(draws)]
                                if tuple(game["battle_seed"]) in seed or len(set(seed)) != len(seed):
                                    raise RuntimeError("Replacement draws overlap recorded random seeds")
                                scores = compare(engine, reply, seat, policies, profiles, [action, proposal], seed)
                                deltas = (scores[1] - scores[0]).tolist()
                                counts["terminal_battles"] += scores.size
                            else:
                                deltas = [[0.] * draws for _ in range(2)]
                            cases.append({"root": root, "rival": rival, "turn": row["turn"], "changed": proposal != action,
                                          "deltas": deltas, "actual": action, "alternative": proposal})
                        policy.record(decision, action)
                    reply = engine.call("choose", seat=seat, action=action)
            if not reply["ended"] or reply["winner"] != game["winner"] or next(trace, None) is not None:
                raise ValueError("A battle did not replay to its recorded outcome")
            counts["games_replayed"] += 1
    return cases, counts


def summarize(cases):
    results = {}
    for rival in (*sorted({case["rival"] for case in cases}), "all"):
        selected = [case for case in cases if rival in (case["rival"], "all")]
        by_pool = defaultdict(list)
        for case in selected:
            by_pool[case["root"]].append(fmean(fmean(values) for values in case["deltas"]))
        effects = [fmean(values) for values in by_pool.values()]
        results[rival] = {"positions": len(selected), "pools": len(by_pool),
                          "changes": sum(case["changed"] for case in selected),
                          "paired_continuation_delta": fmean(effects), "paired_ci95": mean_ci(effects)}
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--traces", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--draws", type=int, default=8)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.output.exists() or args.draws < 2 or args.workers < 1:
        cli.error("Require fresh output and positive draw and worker counts")
    cards = read(CATALOG)
    games, locks, _ = development_games([args.traces], cards)
    modules = (Path(__file__), Path(__file__).parents[1] / "forced_position.py", Path(__file__).with_name("terminal_replay.py"))
    save(args.output / "registration.json", {"source": locks, "implementation": {p.name: digest(p) for p in modules},
         "paired_draws": args.draws, "stage": "development replay only", "continuations": ["joint", "forecast-replies"]})
    started = perf_counter()
    records, counts = [], Counter()
    for rows, subtotal in parallel(collect, games, args.workers, cards, args.draws):
        records.extend(rows)
        counts.update(subtotal)
    result = {"report": summarize(records), "counts": dict(counts), "rows": records, "seconds": perf_counter() - started}
    save(args.output / "audit.json", result)
    print(result["report"], counts, flush=True)


if __name__ == "__main__":
    main()
