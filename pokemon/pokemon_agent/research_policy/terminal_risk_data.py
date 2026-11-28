"""Collect terminal payoff tables for legal simultaneous choices in fresh games."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from ..battle_league import configure_torch
from ..battle_value import opponent
from ..draft_last_pick import other, sample_game
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..features import BattleEncoder
from ..game import BATTLE, PREVIEW, ident
from ..joint import BattleHistory, TurnForecast
from ..public_planning import _diverse, _ordered
from ..sim import FORMAT, SEATS, Showdown, _draft, fingerprint
from ..tactics import SLOTS, load_card_profiles, tactical_actions
from . import rotomai_opponent, vgc_bench_observation
from .reply_guard import EXPERT_SECONDS, missing_counter, own_probes
from .search_selfplay import reserved_pools
from .terminal_gate_audit import digest
from .terminal_panel import public_log, views
from .terminal_reply_audit import FOLLOWUPS, terminal_matrix
from .vgc_bench_checkpoint import load_reviewed_actor
from .vgc_bench_opponent import VgcBenchCourse


STYLES = ("joint", "forecast-replies", "rotomai-awr", "vgc-bench-bc")
OWN_WIDTH, REPLY_WIDTH = 2, 4
ROOT_BANDS = ((1, 2), (3, 5), (5, 9))
SHARD = 32


def encode_menu(encoder, decision, history, menu):
    features = encoder.encode(decision, history=history)
    table = {index: row for index, row in zip(features.action_indices, features.actions, strict=True)}
    return features.state, [table[decision.actions.index(action)] for action in menu]


def open_state(policies, seat, decision, view):
    policy = policies[seat]
    if not hasattr(policy, "choose_with_public_history"):
        return policy(decision)
    if decision.phase == PREVIEW:
        evidence = view["search"]
    else:
        packet = view["pivot"]
        evidence = {"own_proxy": {"pivot": packet}, "protocol_log": public_log(packet["protocol_log"])}
    return policy.choose_with_public_history(decision, seat, evidence)


def sample_case(engine, reply, focal, histories, profiles, roster, encoder, seeds, stats):
    pending = views(reply)
    if set(pending) != set(SEATS):
        return None
    foe = other(focal)
    own, enemy = pending[focal][0], pending[foe][0]
    if own.phase != BATTLE or enemy.phase != BATTLE or not all(own.observation["active"] + own.observation["opponents"]):
        return None
    if len(own.actions) < OWN_WIDTH or len(enemy.actions) < REPLY_WIDTH:
        return None
    ours = own_probes(own, profiles)[:OWN_WIDTH]
    if len(ours) != OWN_WIDTH:
        return None
    rankings = tactical_actions(enemy, card_profiles=profiles)
    replies = _diverse(_ordered(rankings), REPLY_WIDTH)
    if len(replies) != REPLY_WIDTH:
        return None
    extra = missing_counter(enemy, profiles, roster, ours, replies[:-1], perf_counter() + EXPERT_SECONDS)
    if extra is not None and extra not in replies[:-1]:
        replies[-1] = extra
        stats["analytic_alternatives"] += 1
    forecast = TurnForecast(enemy, profiles, roster, histories[foe].revealed)
    analytic = [[forecast._evaluate([*(action[slot] for slot in SLOTS), *(probe[slot] for slot in SLOTS)])[0]
                 for action in replies] for probe in ours]
    state, moves = encode_menu(encoder, own, histories[focal], ours)
    enemy_state, responses = encode_menu(encoder, enemy, histories[foe], replies)
    snapshot = {seat: history.snapshot() for seat, history in histories.items()}
    values = terminal_matrix(engine, reply, profiles, focal, snapshot, ours, replies, seeds, stats)
    return state, moves, enemy_state, responses, analytic, values, own.observation["turn"]


def play(engine, models, args, cards, profiles, encoder, root, focal, style, counts):
    pool, first, actual = sample_game(cards, root)
    foe = other(focal)
    if style == "rotomai-awr":
        expert = rotomai_opponent.RotomCourse(models[style], args.vgc_source, args.parser_runtime, profiles)
    elif style == "vgc-bench-bc":
        expert = VgcBenchCourse(models[style], args.vgc_source, args.parser_runtime, profiles,
                                {ident(card["species"]): card for card in cards})
    else:
        expert = opponent(profiles, style)
    side = opponent(profiles, "joint" if (root // len(STYLES)) % 2 == 0 else "forecast-replies")
    policies = {focal: side, foe: expert}
    roster = _draft(pool, first, lambda seat, decision: policies[seat](decision))
    history = {seat: BattleHistory() for seat in SEATS}
    roster_names = [ident(card["species"]) for card in roster[focal]]
    protocol = {"pivot_seat": foe, "proposal_seats": [foe]} if hasattr(expert, "choose_with_public_history") else {}
    reply = engine.call("start", format=FORMAT, rosters=roster, seed=actual, **protocol)
    start, stop = ROOT_BANDS[((root - args.seed) // len(STYLES)) % len(ROOT_BANDS)]
    rng = Random(f"terminal-risk-data-v1/{root}/{focal}")
    seeds = [tuple(rng.randrange(65536) for _ in range(4)) for _ in range(args.draws)]
    if len(set(seeds)) != args.draws or tuple(actual) in seeds:
        raise ValueError("A panel draw reused the actual randomness")
    featured = None
    for _ in range(500):
        if reply["ended"]:
            counts["games"] += 1
            counts[style] += 1
            return featured
        pending = views(reply)
        for seat, (decision, _) in pending.items():
            history[seat].observe(decision)
        if featured is None and focal in pending and pending[focal][0].phase == BATTLE:
            turn = pending[focal][0].observation["turn"]
            if start <= turn <= stop:
                featured = sample_case(engine, reply, focal, history, profiles, roster_names, encoder, seeds, counts)
        for seat, (decision, view) in pending.items():
            action = decision.validate(open_state(policies, seat, decision, view))
            if decision.phase == BATTLE:
                history[seat].record(decision, action)
            reply = engine.call("choose", seat=seat, action=action)
    raise RuntimeError("A training game did not terminate")


def collect(roots, cards, args):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    encoder = BattleEncoder(profiles)
    models = {"rotomai-awr": rotomai_opponent.load_policy(args.rotom_source, args.rotom_runtime, args.parser_runtime, "awr"),
              "vgc-bench-bc": load_reviewed_actor(args.vgc_source / "bc-100.zip")}
    rows, counts = [], Counter()
    with Showdown(counterfactual_labels=True) as engine:
        for root in roots:
            family = (root - args.seed) % len(STYLES)
            for seat in SEATS:
                position = play(engine, models, args, cards, profiles, encoder, root, seat, STYLES[family], counts)
                if position is not None:
                    rows.append((*position, root, family, SEATS.index(seat)))
    fields = ("state", "actions", "enemy_state", "replies", "analytic", "terminal", "turn", "root", "family", "seat")
    arrays = {name: np.asarray(column, dtype=np.float16 if name in fields[:6] else np.int32)
              for name, column in zip(fields, zip(*rows, strict=True), strict=True)}
    path = args.output / f"{roots[0]}.npz"
    with path.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    path.with_suffix(".partial").replace(path)
    counts["labeled_positions"] += len(rows)
    return path.name, digest(path), dict(counts)


def identity(args):
    simulator = Path(__file__).parents[1]
    files = [simulator / name for name in ("sim.py", "showdown.cjs", "features.py", "joint.py", "forecast.py", "game.py")]
    files.extend(Path(__file__).with_name(name) for name in (
        "terminal_risk_data.py", "terminal_reply_audit.py", "reply_guard.py", "rotomai_opponent.py", "vgc_bench_opponent.py",
    ))
    return {"code": {path.name: digest(path) for path in files},
            "rotom_runtime": rotomai_opponent.runtime_fingerprints(args.rotom_source, args.rotom_runtime),
            "rotom_weights": digest(args.rotom_source / rotomai_opponent.WEIGHTS["awr"][0]),
            "vgc_weight": digest(args.vgc_source / "bc-100.zip"),
            "parser": vgc_bench_observation.parser_fingerprints(args.vgc_source, args.parser_runtime)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("vgc-source", "parser-runtime", "rotom-source", "rotom-runtime", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pools", type=int, required=True)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or args.pools < len(STYLES) or args.draws < 2 or args.workers < 1:
        parser.error("Use fresh output, at least one pool per style, and paired draws")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pools))
    pools = pools_for(cards, roots)
    inputs = identity(args)
    if not reserved_pools(cards, args.prior_workspace, ()).isdisjoint(pools.values()):
        raise ValueError("The terminal-risk corpus requires unused pools")
    save(args.output / "pools.json", {"pools": pools, "catalog": fingerprint(cards), "inputs": inputs, "draws": args.draws,
         "families": STYLES, "unseen_family": "vgc-bench-bc", "windows": ROOT_BANDS, "followups": FOLLOWUPS,
         "terminal_table": [OWN_WIDTH, REPLY_WIDTH, len(FOLLOWUPS), args.draws]})
    start = perf_counter()
    totals, shards = Counter(), {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(collect, roots[i:i + SHARD], cards, args) for i in range(0, len(roots), SHARD)]
        for job in as_completed(jobs):
            name, signature, counts = job.result()
            shards[name] = {"sha256": signature, "counts": counts}
            totals.update(counts)
            print(dict(totals), flush=True)
    if totals["games"] != len(roots) * len(SEATS) or identity(args) != inputs:
        raise RuntimeError("Incomplete fresh games or changed inputs")
    save(args.output / "completed.json", {"counts": dict(totals), "shards": shards, "seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
