"""Collect paired terminal values on fresh games against distinct policy sources."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from ..battle_league import configure_torch
from ..battle_value import opponent
from ..draft_last_pick import sample_game
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, make_decision, ident
from ..joint import BattleHistory, JointPolicy
from ..research_learn80.distill_search import SearchExamples
from ..sim import FORMAT, SEATS, Showdown, _draft, fingerprint
from ..tactics import SLOTS, load_card_profiles
from . import search_selfplay
from .vgc_bench_checkpoint import BC_SHA256, load_reviewed_actor
from .vgc_bench_observation import parser_fingerprints
from .vgc_bench_opponent import VgcBenchCourse


TREATMENTS = ("vgc-bench", "forecast-replies", "joint")
FIELDS = (*search_selfplay.FIELDS, "terminal_draws", "rival")
RESET_MARKER = "|message|The battle's RNG was reset."


def views(reply):
    return {view["seat"]: (make_decision(view["phase"], view["raw"], view["templates"], view["seat"]), view)
            for view in reply["views"]}


def public_log(lines):
    return [line for line in lines if line != RESET_MARKER]


def remove_reset_marker(reply):
    return reply | {"views": [
        view | {"pivot": view["pivot"] | {"protocol_log": public_log(view["pivot"]["protocol_log"])}}
        if "pivot" in view else view
        for view in reply["views"]
    ]}


def advance(engine, reply, policies, override=None):
    for seat, (decision, view) in views(reply).items():
        policy = policies[seat]
        if override is not None and override[0] == seat:
            action = override[1]
            policy.observe(decision)
            policy.record(decision, action)
        elif isinstance(policy, VgcBenchCourse):
            if decision.phase == BATTLE:
                packet = view["pivot"]
                evidence = {"own_proxy": {"pivot": packet}, "protocol_log": public_log(packet["protocol_log"])}
            else:
                evidence = view["search"]
            action = policy.choose_with_public_history(decision, seat, evidence)
        else:
            action = policy(decision)
        reply = engine.call("choose", seat=seat, action=decision.validate(action))
    return reply


def terminal(engine, reply, policies, override):
    for _ in range(500):
        if reply["ended"]:
            return reply["winner"]
        reply = advance(engine, reply, policies, override)
        override = None
    raise RuntimeError("Continuation exceeded 500 simulator requests")


def treatment_menu(menu):
    def defensive(action):
        return tuple(slot["type"] == "switch" or slot.get("move_id") in {"protect", "detect"}
                     for slot in (action[name] for name in SLOTS))
    alternate = next((i for i, action in enumerate(menu[1:12], 1) if defensive(action) != defensive(menu[0])), 1)
    third = next(index for index in range(1, len(menu)) if index != alternate)
    return 0, alternate, third


def winning_value(winner, seat):
    return .5 if winner is None else float(winner == seat)


def compare(engine, reply, actor, foe, policies, make, profiles, indices, menu, draws):
    saved = engine.call("label_root")
    if saved != reply:
        raise RuntimeError("The label snapshot changed the pending observations")
    outcomes = {}
    for index in indices:
        results = []
        for seed in draws:
            branch = engine.call("label_restore", seed=seed)
            if remove_reset_marker(branch) != saved:
                raise RuntimeError("Label restoration changed the legal menu or exposed the random draw")
            continuation = {actor: JointPolicy(profiles), foe: make()}
            for seat, policy in continuation.items():
                if isinstance(policy, JointPolicy):
                    policy.history = BattleHistory.from_snapshot(policies[seat].history.snapshot())
            winner = terminal(engine, branch, continuation, (actor, menu[index]))
            results.append(winning_value(winner, actor))
        outcomes[index] = results
    restored = engine.call("label_restore")
    if restored != saved:
        raise RuntimeError("The original training trajectory did not restore")
    return outcomes, restored


def collect(roots, cards, source, runtime, draws, output):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    examples = SearchExamples(profiles)
    public_cards = {ident(card["species"]): card for card in cards}
    actor_net = load_reviewed_actor(source / "bc-100.zip")
    counts, data = Counter(), []
    began = perf_counter()
    with Showdown(counterfactual_labels=True) as engine:
        for root in roots:
            pool, first, actual = sample_game(cards, root)
            style = TREATMENTS[root % len(TREATMENTS)]
            for leg, (actor, foe) in enumerate((SEATS, SEATS[::-1])):
                def make():
                    if style == "vgc-bench":
                        return VgcBenchCourse(actor_net, source, runtime, profiles, public_cards)
                    return opponent(profiles, style)
                policies = {actor: JointPolicy(profiles), foe: make()}
                rosters = _draft(pool, first, lambda seat, decision: policies[seat](decision))
                evidence = {"proposal_seats": [foe], "pivot_seat": foe} if style == "vgc-bench" else {}
                reply = engine.call("start", format=FORMAT, rosters=rosters, seed=actual, **evidence)
                rng = Random(f"terminal-panel-v1/{root}/{leg}")
                seeds = [tuple(rng.randrange(65536) for _ in range(4)) for _ in range(draws)]
                if len(set(seeds)) != len(seeds) or actual in seeds:
                    raise RuntimeError("Terminal branch seeds require independent paired draws")
                target_turn = (1, 2, 3, 4)[root % 4]
                rows, reviewed = [], False
                for _ in range(500):
                    if reply["ended"]:
                        break
                    current = views(reply).get(actor)
                    if current is None or current[0].phase != BATTLE or len(current[0].actions) < 2:
                        reply = advance(engine, reply, policies)
                        continue
                    decision, _ = current
                    features, menu = examples.encode_menu(decision, policies[actor])
                    turn = decision.observation["turn"]
                    forced = not all(decision.observation["active"])
                    labels = np.full((len(features[4]), draws), -1., dtype=np.float32)
                    anchor = policies[actor].rank(decision)[0][0]
                    chosen = menu.index(anchor) if anchor in menu else 0
                    if not reviewed and not forced and turn >= target_turn and len(menu) >= 3:
                        indices = treatment_menu(menu)
                        outcomes, reply = compare(engine, reply, actor, foe, policies, make, profiles, indices, menu, seeds)
                        for index, value in outcomes.items():
                            labels[index] = value
                        counts["labeled_positions"] += 1
                        counts["terminal_continuations"] += len(indices) * draws
                        counts["discordant_positions"] += int(np.ptp(labels[list(indices)].mean(axis=1)) > 0)
                        reviewed = True
                    rows.append((*features, chosen, labels, turn, forced))
                    reply = advance(engine, reply, policies, (actor, menu[chosen]))
                if not reply["ended"]:
                    raise RuntimeError("Training trajectory exceeded 500 simulator requests")
                outcome = winning_value(reply["winner"], actor)
                for *features, action, labels, turn, forced in rows:
                    means = labels.mean(axis=1)
                    data.append((*features, action, action, outcome, means, 4 * root + 2 * leg + leg, turn, forced,
                                 np.zeros_like(means), means >= 0, labels, TREATMENTS.index(style)))
                counts["games"] += 1
                counts[style] += 1
    floats = {"state", "actions", "mons", "outcome", "branches", "search", "terminal_draws"}
    boolean = {"legal", "forced", "scored"}
    arrays = {key: np.asarray(values, dtype=np.float32 if key in floats else np.bool_ if key in boolean else np.int32)
              for key, values in zip(FIELDS, zip(*data, strict=True), strict=True)}
    np.savez_compressed(output, **arrays)
    return dict(counts, rows=len(data), worker_seconds=perf_counter() - began)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--pools", type=int, required=True)
    cli.add_argument("--draws", type=int, default=4)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--prior-workspace", type=Path, action="append", default=[])
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() or args.pools < 3 or args.workers < 1 or args.draws < 2:
        cli.error("Use a fresh output, three or more pools, and at least two branch draws")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pools))
    pool_ids = pools_for(cards, roots)
    old = search_selfplay.reserved_pools(cards, args.prior_workspace, ())
    if len(set(pool_ids.values())) != len(roots) or not old.isdisjoint(pool_ids.values()):
        raise ValueError("Terminal labels require wholly unused card pools")
    parser = parser_fingerprints(args.source, args.runtime)
    digest = sha256(Path(__file__).read_bytes()).hexdigest()
    save(args.output / "pools.json", {"pools": pool_ids, "catalog": fingerprint(cards), "draws": args.draws,
         "parser": parser, "source_sha256": digest, "actor": BC_SHA256, "treatments": TREATMENTS})
    began = perf_counter()
    totals = Counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        futures = [workers.submit(collect, roots[i:i + 12], cards, args.source, args.runtime, args.draws,
                                  args.output / f"{roots[i]}.npz") for i in range(0, len(roots), 12)]
        for future in as_completed(futures):
            totals.update(future.result())
            print(dict(totals), flush=True)
    if digest != sha256(Path(__file__).read_bytes()).hexdigest() or parser != parser_fingerprints(args.source, args.runtime):
        raise RuntimeError("Terminal panel inputs changed during collection")
    save(args.output / "completed.json", {"counts": dict(totals), "seconds": perf_counter() - began})


if __name__ == "__main__":
    main()
