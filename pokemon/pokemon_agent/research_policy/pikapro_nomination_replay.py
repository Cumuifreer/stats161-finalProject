"""Compare legal nominations on archived public decisions with independently paired continuations."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ..draft_league import parallel, read, save
from ..game import PREVIEW, ident
from ..joint import JointPolicy
from ..lab85 import CATALOG, MODELS
from ..planning_bench import configure_worker
from ..reply_lineup import ReplyLineup
from ..sim import FORMAT, SEATS, Showdown
from ..tactics import load_card_profiles
from . import pikapro_matches, search_continuation_audit
from .terminal_gate_audit import digest, estimate
from .terminal_panel import public_log, views
from .terminal_replay import WINDOWS, development_games


ARMS = ("frozen", "supervised", "league", "typed")


def replay(engine, worker, profiles, lineups, by_card, indexed, rl, models, job, draws, counts):
    _, root, pool, rival, game = job
    actor = game["actor"]
    policy = {seat: JointPolicy(profiles) for seat in SEATS}
    proposals = [pikapro_matches.LearnedCourse(rl, *model[:2], indexed, profiles, "cpu", *model[2:])
                 for model in models]
    trace = iter(game["trace"])
    rosters = {seat: [by_card[name] for name in ids] for seat, ids in game["roster"].items()}
    reply = engine.call("start", format=FORMAT, rosters=rosters, seed=game["battle_seed"],
                        pivot_seat=actor, proposal_seats=[actor])
    preview, done, results = None, set(), []
    rng = Random(f"nomination-replay-v1/{pool}/{rival}/{actor}")
    for _ in range(500):
        if reply["ended"]:
            break
        actions = {}
        for seat, (decision, view) in views(reply).items():
            policy[seat].observe(decision)
            if decision.phase == PREVIEW:
                action = decision.validate(game["lineups"][seat])
                if seat == actor:
                    preview = decision, action
                    for model in proposals:
                        model.local.observe(decision)
                        model.channel.receive(decision, seat, view["search"])
            else:
                event = next(trace, None)
                turn = decision.observation["turn"]
                if event is None or (event["seat"], event["turn"]) != (seat, turn):
                    raise RuntimeError(f"Replay drift at {root}/{actor}/{rival}/{turn}")
                action = decision.validate(event["action"])
                window = 0 if turn <= 2 else 1 if turn <= 5 else 2
                if seat == actor and window not in done and len(decision.actions) >= 18 and not search_continuation_audit.search_evidence(view)["force_switch"]:
                    done.add(window)
                    pivot = view["pivot"]
                    evidence = {"protocol_log": public_log(pivot["protocol_log"]), "own_proxy": {"pivot": pivot}}
                    choices = [action]
                    for name, model in zip(ARMS[1:], proposals, strict=True):
                        before = model.metrics["moving_projected"]
                        candidate = model.choose_with_public_history(decision, seat, evidence)
                        if model.metrics["moving_projected"] == before:
                            candidate = action
                            counts[f"{name}_fallback"] += 1
                        choices.append(decision.validate(candidate))
                    options = []
                    for candidate in choices:
                        if candidate not in options:
                            options.append(candidate)
                    seeds = [tuple(rng.randrange(65536) for _ in range(4)) for _ in range(draws)]
                    if tuple(game["battle_seed"]) in seeds or len(set(seeds)) != draws:
                        raise RuntimeError("Continuation seeds must be distinct from the recorded battle")
                    outcomes = []
                    if len(options) > 1:
                        history = {player: own.history.snapshot() for player, own in policy.items()}
                        outcomes = search_continuation_audit.compare(
                            engine, worker, profiles, lineups, reply, actor, preview, history, options, seeds, counts)
                    counts[WINDOWS[window]] += 1
                    results.append(dict(root=int(root), rival=rival, seat=actor, window=WINDOWS[window],
                                        turn=turn, options=options, outcomes=outcomes,
                                        nominees=dict(zip(ARMS, map(options.index, choices), strict=True))))
            actions[seat] = decision, action
        for seat, (decision, action) in actions.items():
            policy[seat].record(decision, action)
            reply = engine.call("choose", seat=seat, action=action)
    if not reply["ended"] or reply["winner"] != game["winner"] or next(trace, None) is not None:
        raise RuntimeError(f"Original winner did not replay at {root}/{actor}/{rival}")
    counts["verified_games"] += 1
    return results


def collect(jobs, cards, args):
    from ..battle_league import configure_torch

    configure_torch()
    paths = (args.anchor, args.trained, args.typed)
    rl, models = pikapro_matches.load(SimpleNamespace(source=args.source, runtime=args.runtime, device="cpu"),
                                      paths, cards)
    if [model[2:] for model in models] != [("legacy", "masked"), ("legacy", "masked"), ("legacy", "visible")]:
        raise ValueError("Require the two masked and one visible action models")
    profiles = load_card_profiles(cards, with_sets=True)
    lineups = ReplyLineup(MODELS / "lineup-belief.json", cards, profiles)
    by_card = {card["card_id"]: card for card in cards}
    indexed = {ident(card["species"]): card for card in cards}
    counts, results = Counter(), []
    with Showdown(counterfactual_labels=True) as engine, Showdown(public_search=True) as worker:
        configure_worker(worker, cards, MODELS / "value-v2.json")
        for job in jobs:
            results.extend(replay(engine, worker, profiles, lineups, by_card, indexed, rl, models, job, args.draws, counts))
    return results, counts


def report(rows, draws):
    buckets = {"all": rows}
    for key in ("rival", "window"):
        for name in {row[key] for row in rows}:
            buckets[name] = [row for row in rows if row[key] == name]
    comparisons = (("supervised", "frozen"), ("league", "frozen"), ("typed", "frozen"), ("league", "supervised"))
    result = {}
    for name, group in buckets.items():
        values = np.zeros((len(ARMS), len(group), len(search_continuation_audit.CONTINUATIONS), draws), dtype=np.float32)
        roots = np.asarray([row["root"] for row in group])
        for i, row in enumerate(group):
            if row["outcomes"]:
                for arm, policy in enumerate(ARMS):
                    values[arm, i] = row["outcomes"][row["nominees"][policy]]
        result[name] = {}
        for candidate, control in comparisons:
            direction = values[ARMS.index(candidate)] - values[ARMS.index(control)]
            selected = np.asarray([row["nominees"][candidate] != row["nominees"][control] for row in group])
            per_style = {}
            for index, style in enumerate(search_continuation_audit.CONTINUATIONS):
                per_style[style] = estimate(roots, direction[:, index], selected)
                if control == "frozen":
                    lo, hi = np.split(direction[:, index], 2, axis=1)
                    # Estimate a search gate on one draw set and score it on the other.
                    first, second = (part.mean(1) >= .125 for part in (lo, hi))
                    cross = np.concatenate((lo * second[:, None], hi * first[:, None]), axis=1)
                    per_style[style]["independent_gate"] = estimate(roots, cross, first | second)
            result[name][f"{candidate}_vs_{control}"] = per_style
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "anchor", "trained", "typed", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--trace", type=Path, action="append", required=True)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.draws < 4 or args.draws % 2 or args.workers < 1:
        parser.error("Choose fresh output, positive workers and at least four splits of paired draws")
    cards = read(CATALOG)
    jobs, traces, sampling = development_games(args.trace, cards)
    paths = (args.anchor, args.trained, args.typed)
    paths += tuple(path.parent / "config.json" for path in paths)
    paths += (Path(__file__), Path(pikapro_matches.__file__), Path(search_continuation_audit.__file__),
              Path("pokemon_agent/showdown.cjs"), Path("package-lock.json"), MODELS / "value-v2.json",
              MODELS / "lineup-belief.json", args.source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl")
    locks = {str(path): digest(path) for path in paths}
    save(args.output / "registration.json", {"inputs": locks, "traces": traces, "sampling": sampling,
         "recorded_development_games": len(jobs), "draws": args.draws, "api_attempts": 0,
         "scope": "conditional terminal continuations from archived, sampled Battle observations"})
    start = perf_counter()
    rows, totals = [], Counter()
    for results, counts in parallel(collect, jobs, args.workers, cards, args):
        rows.extend(results)
        totals.update(counts)
        print(dict(totals), flush=True)
    if len(jobs) != totals["verified_games"] or not rows:
        raise RuntimeError("Incomplete development replay")
    if {str(path): digest(path) for path in paths} != locks or any(
        digest(Path(path) / name) != value for path, files in traces.items() for name, value in files.items()
    ):
        raise RuntimeError("A registered input changed")
    save(args.output / "audit.json", {"report": report(rows, args.draws), "counts": dict(totals), "rows": rows,
         "wall_seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
