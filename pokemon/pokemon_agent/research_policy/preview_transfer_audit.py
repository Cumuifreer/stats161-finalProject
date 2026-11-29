"""Recheck lineups on recorded development rosters with novel paired continuations."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import torch

from ..battle_league import configure_torch
from ..battle_value import opponent
from ..combination_preview import preview_snapshot
from ..combination_space import CardSpace
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..game import PREVIEW
from ..lineup import LineupPolicy, index_cards
from ..planning_preview import diverse_deployments
from ..preview85 import neural_rank
from ..research_learn80.preview_outcome import PreviewOutcome
from ..sim import SEATS, Showdown, play_battle
from ..tactics import load_card_profiles, tactical_actions
from .abra_opponent import AbraCourse, AbraEngine, fingerprints


ARMS = ("recorded", "anchor", "tactical", "learned")
CONTINUATIONS = (("forecast-replies", "joint"), ("joint", "forecast-replies"), ("forecast", "abra"))


def complete_battle(engine, rosters, seed, seat, lineups, styles, cards, profiles, args, abra):
    enemy = "p2" if seat == "p1" else "p1"
    policies = {seat: opponent(profiles, styles[0]),
                enemy: (AbraCourse(abra, args.parser_source, args.parser_runtime, cards, profiles)
                        if styles[1] == "abra" else opponent(profiles, styles[1]))}

    def choose(player, decision, view):
        policy = policies[player]
        if decision.phase == PREVIEW:
            if hasattr(policy, "observe"):
                policy.observe(decision)
            return decision.validate(lineups[player])
        if isinstance(policy, AbraCourse):
            return decision.validate(policy.choose_with_public_history(decision, player, view["search"]))
        return decision.validate(policy(decision))

    result = play_battle(engine, rosters, policies, 0, seed, choose)
    return float(result == seat) if result is not None else .5


def run_pools(args, cards, pools):
    configure_torch()
    config = read(args.checkpoint / "config.json")
    model = PreviewOutcome(**config["network"]).eval()
    model.load_state_dict(torch.load(args.checkpoint / "state_dict.pt", map_location="cpu", weights_only=True))
    index = {card["card_id"]: card for card in cards}
    profiles = load_card_profiles(cards, with_sets=True)
    space = CardSpace(cards, profiles)
    results = {}
    with ExitStack() as stack:
        engine = stack.enter_context(Showdown())
        anchor_worker = stack.enter_context(Showdown())
        abra = stack.enter_context(AbraEngine(args.abra_source))
        for root, rivals in pools.items():
            matches = results.setdefault(root, {})
            for rival, pair in rivals.items():
                matches[rival] = []
                for game in pair:
                    seat = game["actor"]
                    enemy = next(other for other in SEATS if other != seat)
                    rosters = {player: [index[card] for card in game["roster"][player]] for player in SEATS}
                    decisions = preview_snapshot(rosters, game["battle_seed"], engine)
                    ours, theirs = decisions[seat], decisions[enemy]
                    opponent_choices = tactical_actions(theirs)
                    plausible = diverse_deployments(opponent_choices, opponent_choices[0], 4)
                    frozen = ours.validate(game["lineups"][seat])
                    reference = theirs.validate(game["lineups"][enemy])
                    counter = next((action for action in plausible if action != reference), plausible[0])
                    anchor = LineupPolicy(profiles, index_cards(cards), anchor_worker)(ours)
                    choices = (frozen, anchor, tactical_actions(ours)[0], neural_rank(ours, plausible, space, model)[0])
                    rng = Random(f"preview-transfer-audit-v1/{root}/{rival}/{seat}")
                    scenarios = [(style, reply, [rng.randrange(65536) for _ in range(4)])
                                 for style in CONTINUATIONS for reply in (reference, counter) for _ in range(2)]
                    scored = []
                    for action in choices:
                        if any(action == selected for selected, _ in scored):
                            continue
                        scores = [complete_battle(engine, rosters, seed, seat, {seat: action, enemy: reply},
                                                  style, cards, profiles, args, abra)
                                  for style, reply, seed in scenarios]
                        scored.append((action, scores))
                    matches[rival].append({
                        "actor": seat, "selected_lineups": dict(zip(ARMS, choices, strict=True)),
                        "results": {arm: next(scores for selected, scores in scored if action == selected)
                                    for arm, action in zip(ARMS, choices, strict=True)},
                        "continuations": len(scored) * len(scenarios),
                    })
    return results


def summarize(matches, opponents):
    report = {}
    for rival in opponents:
        groups = [list(group[rival]) if rival else [game for pair in group.values() for game in pair]
                  for group in matches.values()]
        cases = [game for group in groups for game in group]
        arms = {}
        for arm in ARMS:
            delta = [fmean(fmean(game["results"][arm]) - fmean(game["results"]["recorded"]) for game in group)
                     for group in groups]
            arms[arm] = {"continuation_win_rate": fmean(fmean(game["results"][arm]) for game in cases),
                         "delta": fmean(delta), "pool_ci95": mean_ci(delta),
                         "changed_lineups": sum(game["selected_lineups"][arm] != game["selected_lineups"]["recorded"]
                                                for game in cases)}
        report[rival or "all"] = {"pools": len(groups), "match_rosters": len(cases),
                                  "continuations": sum(game["continuations"] for game in cases), "arms": arms}
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--traces", required=True, type=Path)
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument("--abra-source", required=True, type=Path)
    cli.add_argument("--parser-source", required=True, type=Path)
    cli.add_argument("--parser-runtime", required=True, type=Path)
    cli.add_argument("--workers", default=3, type=int)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.workers < 1:
        cli.error("Use a fresh output and a positive worker count")
    registration = read(args.traces / "registration.json")
    if registration["frozen"].get("blind") is not False:
        raise ValueError("The opening audit only uses recorded development rosters")
    trace_file = args.traces / "matches.json"
    traces = read(trace_file)
    pools = traces["records"]["frozen"]
    if set(pools) != set(registration["pools"]):
        raise ValueError("The registered trace batch is incomplete")
    cards = read(CATALOG)
    lock = fingerprints(args.abra_source, args.parser_source, args.parser_runtime)
    sources = [Path(__file__), CATALOG, trace_file, args.traces / "registration.json",
               args.checkpoint / "config.json", args.checkpoint / "state_dict.pt"]
    lock["audit"] = {str(path): sha256(path.read_bytes()).hexdigest() for path in sources}
    save(args.output / "registration.json", {"sources": lock, "reuse": "development roster diagnostic",
         "source_fingerprints": traces["pools"], "arms": ARMS, "continuation_policies": CONTINUATIONS,
         "draws_per_enemy_lineup_and_style": 2})
    started = perf_counter()
    outcomes = {}
    groups = [dict(list(pools.items())[i::args.workers]) for i in range(args.workers)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        tasks = [workers.submit(run_pools, args, cards, group) for group in groups if group]
        for task in as_completed(tasks):
            batch = task.result()
            outcomes.update(batch)
            for root, group in batch.items():
                save(args.output / "batches" / f"{root}.json", group)
    if fingerprints(args.abra_source, args.parser_source, args.parser_runtime) != {
        name: value for name, value in lock.items() if name != "audit"
    } or any(sha256(path.read_bytes()).hexdigest() != lock["audit"][str(path)] for path in sources):
        raise RuntimeError("The opening audit inputs changed")
    rivals = tuple(next(iter(pools.values())))
    result = {"report": summarize(outcomes, (None, *rivals)), "records": outcomes,
              "seconds": perf_counter() - started, "stage": "development continuations from fixed rosters"}
    save(args.output / "audit.json", result)
    print(result["report"], flush=True)


if __name__ == "__main__":
    main()
