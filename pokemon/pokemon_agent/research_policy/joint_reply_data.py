"""Collect legal joint-action demonstrations across independent offline teachers."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np

from ..battle_league import configure_torch
from ..battle_value import opponent
from ..draft_last_pick import sample_game
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..features import BattleEncoder
from ..game import BATTLE, ident
from ..joint import BattleHistory
from ..sim import SEATS, Showdown, _draft, fingerprint, play_battle
from ..tactics import load_card_profiles
from .abra_opponent import AbraCourse, AbraEngine, fingerprints as abra_lock
from .rotomai_opponent import RotomCourse, WEIGHTS, load_policy, runtime_fingerprints
from .search_selfplay import reserved_pools
from .terminal_gate_audit import digest
from .vgc_bench_checkpoint import load_reviewed_actor
from .vgc_bench_observation import parser_fingerprints
from .vgc_bench_opponent import VgcBenchCourse


TEACHERS = ("joint", "forecast-replies", "abra", "rotomai-awr", "vgc-bench-bc")
ROLLINS = ("joint", "forecast-replies", "tactical")
VERSION = 1


def locked_inputs(args):
    internal = Path(__file__).parents[1]
    names = ("features.py", "sim.py", "showdown.cjs", "game.py", "battle_value.py", "joint.py", "forecast.py", "tactics.py")
    paths = [internal / name for name in names]
    paths.extend(Path(__file__).with_name(name) for name in (
        "joint_reply_data.py", "abra_opponent.py", "rotomai_opponent.py", "vgc_bench_opponent.py", "vgc_bench_checkpoint.py",
    ))
    return {"code": {path.name: digest(path) for path in paths},
            "parser": parser_fingerprints(args.vgc_source, args.parser_runtime),
            "abra": abra_lock(args.abra_source, args.vgc_source, args.parser_runtime),
            "rotomai": runtime_fingerprints(args.rotom_source, args.rotom_runtime),
            "rotomai_weights": digest(args.rotom_source / WEIGHTS["awr"][0]),
            "vgc_bench_weights": digest(args.vgc_source / "bc-100.zip")}


def save_shard(path, rows):
    if not rows:
        raise ValueError("A shard contains no joint decisions")
    roots, teacher, seats, turns, states, actions, labels = zip(*rows, strict=True)
    offsets = np.cumsum([0, *map(len, actions)], dtype=np.int64)
    partial = path.with_suffix(".partial")
    with partial.open("wb") as file:
        np.savez_compressed(file, roots=roots, teacher=teacher, seat=seats, turn=turns,
                            state=np.asarray(states, dtype=np.float16),
                            actions=np.concatenate([np.asarray(menu, dtype=np.float16) for menu in actions]),
                            offsets=offsets, target=np.asarray(labels, dtype=np.int16))
    partial.replace(path)
    return {"positions": len(rows), "actions": int(offsets[-1]), "sha256": digest(path)}


def collect(roots, cards, args):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    encoder = BattleEncoder(profiles)
    catalog = {ident(card["species"]): card for card in cards}
    counts, rows, games, shards = Counter(), [], [], {}
    with ExitStack() as stack:
        engine = stack.enter_context(Showdown())
        abra = stack.enter_context(AbraEngine(args.abra_source))
        rotom = load_policy(args.rotom_source, args.rotom_runtime, args.parser_runtime, "awr")
        vgc = load_reviewed_actor(args.vgc_source / "bc-100.zip")
        for offset, root in enumerate(roots):
            if offset % args.shard_size == 0:
                path = args.output / f"{root}.npz"
            pool, first, battle_seed = sample_game(cards, root)
            index = (root - args.seed) % len(TEACHERS)
            name = TEACHERS[index]
            for seat in SEATS:
                if name == "abra":
                    teacher = AbraCourse(abra, args.vgc_source, args.parser_runtime, cards, profiles)
                elif name == "rotomai-awr":
                    teacher = RotomCourse(rotom, args.vgc_source, args.parser_runtime, profiles)
                elif name == "vgc-bench-bc":
                    teacher = VgcBenchCourse(vgc, args.vgc_source, args.parser_runtime, profiles, catalog)
                else:
                    teacher = opponent(profiles, name)
                rival = SEATS[1 - SEATS.index(seat)]
                variation = ((root - args.seed) // len(TEACHERS)) % len(ROLLINS)
                policies = {seat: teacher, rival: opponent(profiles, ROLLINS[variation])}
                history = BattleHistory()
                rosters = _draft(pool, first, lambda player, decision: policies[player](decision))

                def choose(player, decision, view):
                    policy = policies[player]
                    if hasattr(policy, "choose_with_public_history") and (
                        decision.phase == BATTLE or getattr(policy, "needs_preview_request", False)
                    ):
                        action = policy.choose_with_public_history(decision, player, view["search"])
                    else:
                        action = policy(decision)
                    action = decision.validate(action)
                    if player == seat:
                        history.observe(decision)
                        if decision.phase == BATTLE and len(decision.actions) > 1 and all(decision.observation["active"]):
                            encoded = encoder.encode(decision, history=history)
                            index_in_menu = decision.actions.index(action)
                            if encoded.action_indices[index_in_menu] != index_in_menu:
                                raise ValueError("An action is absent from its own full legal menu")
                            rows.append((int(root), index, SEATS.index(seat), decision.observation["turn"],
                                         encoded.state, encoded.actions, index_in_menu))
                        if decision.phase == BATTLE:
                            history.record(decision, action)
                    counts[f"{name}/{decision.phase}"] += player == seat
                    return action

                winner = play_battle(engine, rosters, policies, root, battle_seed, choose)
                games.append({"root": root, "teacher": name, "teacher_seat": seat, "winner": winner,
                              "rollin": ROLLINS[variation], "metrics": dict(getattr(teacher, "metrics", {}))})
                counts[name] += 1
            if (offset + 1) % args.shard_size == 0 or offset + 1 == len(roots):
                shards[path.name] = save_shard(path, rows)
                print(f"Saved {path.name} with {len(rows)} decisions", flush=True)
                rows.clear()
    return shards, counts, games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vgc-source", "parser-runtime", "abra-source", "rotom-source", "rotom-runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pools", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=96)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or args.pools < len(TEACHERS) or min(args.workers, args.shard_size) < 1:
        parser.error("Use a fresh output, at least one pool per teacher and positive workers")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pools))
    pools = pools_for(cards, roots)
    if not reserved_pools(cards, args.prior_workspace, ()).isdisjoint(pools.values()):
        raise ValueError("A training pool already appeared")
    inputs = locked_inputs(args)
    save(args.output / "pools.json", {"pools": pools, "catalog": fingerprint(cards), "version": VERSION,
                                     "teachers": TEACHERS, "rollins": ROLLINS, "inputs": inputs,
                                     "unseen_teacher": "vgc-bench-bc", "shard_size": args.shard_size})
    start = perf_counter()
    counts, shards, games = Counter(), {}, []
    for worker_shards, subtotal, results in parallel(collect, roots, args.workers, cards, args):
        counts.update(subtotal)
        games.extend(results)
        shards.update(worker_shards)
        print(len(games), sum(shard["positions"] for shard in shards.values()), flush=True)
    if locked_inputs(args) != inputs or {(row["root"], row["teacher_seat"]) for row in games} != {
        (root, seat) for root in roots for seat in SEATS
    } or len(games) != len(roots) * len(SEATS):
        raise RuntimeError("Source changed or the paired corpus is incomplete")
    save(args.output / "completed.json", {"seconds": perf_counter() - start, "shards": shards,
                                          "counts": dict(counts), "games": games})


if __name__ == "__main__":
    main()
