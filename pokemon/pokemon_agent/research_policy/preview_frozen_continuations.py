"""Measure Preview alternatives with the frozen champion's own Battle executor offline."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .. import lab85, quicksilver80
from ..combination_preview import preview_snapshot
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..game import BATTLE, BATTLE_BANK, DECISION_LIMIT, PREVIEW, ident
from ..joint import JointPolicy
from ..preview85 import independent_draws
from ..sim import SEATS, play_battle
from .reply_guard_matches import BASE_EVALUATE
from .terminal_gate_audit import digest


def replay_cases(references, per_opponent):
    groups = defaultdict(list)
    for reference in references:
        arms = read(reference)["records"]
        for root, rows in sorted(arms["frozen"].items()):
            for rival, baseline in sorted(rows.items()):
                after = {g["actor"]: g for g in arms["native-preview"][root][rival]}
                for game in baseline:
                    seat = game["actor"]
                    variation = after[seat]
                    if variation["preview_selection"] is None:
                        continue
                    groups[rival].append((int(root), rival, seat, game["roster"], game["public_preview_forecast"],
                        game["lineups"][seat], variation["lineups"][seat],
                        int(variation["winner"] == seat) - int(game["winner"] == seat)))
    return [row for group in groups.values() for row in group[:per_opponent]]


def evaluate(indices, cases, cards, args, spec):
    by_id = {card["card_id"]: card for card in cards}
    results = {}
    for index in indices:
        root, rival, actor, draft, forecast, anchor, alternative, actual_delta = cases[index]
        foe = next(seat for seat in SEATS if seat != actor)
        rosters = {"p1": [by_id[c] for c in draft[actor]], "p2": [by_id[c] for c in draft[foe]]}
        hypotheses = {}
        for lineup, _ in forecast:
            hypotheses.setdefault(frozenset(map(ident, lineup["bring"])), lineup)
        styles = list(zip(("ace-code", "joint"), hypotheses.values()))
        started = perf_counter()
        pairs = []
        for world, (style, opponent_lineup) in enumerate(styles):
            branch = []
            for choice in (anchor, alternative):
                def play(experiment, catalog, seed, seat, enemy, external, indexed, candidate):
                    if seat != "p1":
                        return {}
                    engine = experiment.league.engine
                    prior_request = preview_snapshot(
                        {s: [by_id[c] for c in draft[s]] for s in SEATS}, [432, 4, 40, 731], engine)[actor]
                    draws = independent_draws(prior_request, "native-showdown-confirm-v1", len(styles))
                    initial = draws[world]
                    number = int.from_bytes(b"".join(part.to_bytes(2, "big") for part in initial), "big")
                    opponent = (candidate.preview.reviewer.models[style]
                                if style != "joint" else JointPolicy(experiment.profiles))
                    if style != "joint":
                        opponent.setup(number, "p2", "p1")
                    policies = {"p1": candidate, "p2": opponent}
                    moves, clocks = defaultdict(int), defaultdict(float)

                    def choose(player, decision, view):
                        before = perf_counter()
                        policy = policies[player]
                        if decision.phase == PREVIEW:
                            action = decision.validate(choice if player == "p1" else opponent_lineup)
                            if player == "p1":
                                candidate.battle.observe_preview(decision, action)
                                candidate.battle.opening_forecast = forecast
                            elif style == "joint":
                                opponent.observe(decision)
                            return action
                        left = max(0., BATTLE_BANK - clocks[player])
                        decision = replace(decision, seconds_left=min(DECISION_LIMIT[BATTLE], left),
                                           bank_seconds_left=left)
                        if player == "p1":
                            action = policy.choose_with_public_history(decision, player, view.get("search"))
                        elif style == "joint":
                            action = policy(decision)
                        else:
                            action = policy.choose(decision, view)
                        elapsed = perf_counter() - before
                        if elapsed >= decision.seconds_left:
                            raise TimeoutError("A continuation decision exceeded the Battle clock")
                        moves[player] += 1
                        clocks[player] += elapsed
                        return decision.validate(action)

                    winner = play_battle(engine, rosters, policies, number, initial, choose)
                    return {"win": .5 if winner is None else float(winner == "p1"),
                            "moves": dict(moves), "seconds": dict(clocks),
                            "planner": dict(candidate.planning_counts)}

                with patch.object(lab85, "play", play):
                    games, _ = BASE_EVALUATE(root, cards, "ace-code", args, "frozen", spec)
                branch.append(games[0])
            pairs.append({"world": world, "style": style, "before": branch[0], "after": branch[1]})
        results[index] = {"pool": root, "opponent": rival, "seat": actor, "actual_delta": actual_delta,
                          "pairs": pairs, "seconds": perf_counter() - started}
    return results


def run(args):
    if args.output.exists() or min(args.per_opponent, args.workers) < 1:
        raise ValueError("Use a fresh output and positive worker and case counts")
    catalog = Path(CATALOG)
    candidate = Path("checkpoints/research80/draft-bundles-candidate.json")
    args.teacher = args.lineup = Path("checkpoints/research-learn80/preview-outcome-v1")
    args.deepseek = None
    cards, spec = read(catalog), read(candidate)
    cases = replay_cases(args.reference, args.per_opponent)
    files = (*args.reference, catalog, candidate, Path(__file__))

    def snapshot():
        return quicksilver80.freeze(args.ace_trainer, args.quicksilver, spec, len(cases), False,
                                   ["ace-code", "joint"], args.workers, cards) | {
            "diagnosis": {str(path): digest(path) for path in files}}

    locked = snapshot()
    save(args.output / "registration.json", {"inputs": locked, "cases": [case[:3] for case in cases],
          "scope": "Previously registered interventions; public hypothetical rivals and independent RNG only.",
          "reply_agreement": "Unrecorded; strategy uses its default prior", "api_attempts": 0})
    records = {}
    start = perf_counter()
    for batch in parallel(evaluate, list(range(len(cases))), args.workers, cases, cards, args, spec):
        for key, value in batch.items():
            records[key] = value
            save(args.output / "cases" / f"{key}.json", value)
            print(value["pool"], value["opponent"], value["seat"], round(value["seconds"], 2), flush=True)
    if len(records) != len(cases) or locked != snapshot():
        raise RuntimeError("The registered diagnostic inputs or case count changed")
    save(args.output / "report.json", {"records": [records[i] for i in sorted(records)],
         "wall_seconds": perf_counter() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("output", "ace-trainer", "quicksilver"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--per-opponent", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
