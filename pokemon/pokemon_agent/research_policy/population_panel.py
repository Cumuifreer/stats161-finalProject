"""Collect matched terminal labels across opening, middle, and late Battle play."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from json import dumps, loads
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
from ..game import BATTLE
from ..joint import BattleHistory, JointPolicy
from ..research_learn80.distill_search import WIDTH, SearchExamples
from ..sim import FORMAT, SEATS, Showdown, _draft, fingerprint
from ..tactics import load_card_profiles
from . import rotomai_opponent, search_selfplay, vgc_bench_observation
from .terminal_gate_audit import digest
from .terminal_panel import FIELDS, public_log, remove_reset_marker, views, winning_value
from .terminal_replay import alternatives


TREATMENTS = ("joint", "forecast-replies", "rotomai-awr")
OWN_STYLES = ("joint", "forecast-replies")
WINDOWS = ("opening", "middle", "late")
SHARD_POOLS = 12


def advance(engine, reply, policies, override=None):
    for seat, (decision, view) in views(reply).items():
        policy = policies[seat]
        if override and override[0] == seat:
            action = override[1]
            policy.observe(decision)
            policy.record(decision, action)
        elif isinstance(policy, rotomai_opponent.RotomCourse):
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


def finish(engine, reply, policies, move):
    for _ in range(500):
        if reply["ended"]:
            return reply["winner"]
        reply = advance(engine, reply, policies, override=move)
        move = None
    raise RuntimeError("A terminal continuation exceeded 500 requests")


def compare(engine, reply, actor, make_policies, history, menu, indices, draws):
    saved = engine.call("label_root")
    if saved != reply:
        raise RuntimeError("The counterfactual checkpoint changed the live request")
    labels = np.full((WIDTH, len(draws)), -1., dtype=np.float32)
    for index in indices:
        for i, seed in enumerate(draws):
            branch = engine.call("label_restore", seed=seed)
            if remove_reset_marker(branch) != saved:
                raise RuntimeError("The branch changed the legal actions or exposed its seed")
            policies = make_policies(OWN_STYLES[i % len(OWN_STYLES)])
            for seat, snapshot in history.items():
                policies[seat].history = BattleHistory.from_snapshot(snapshot)
            winner = finish(engine, branch, policies, (actor, menu[index]))
            labels[index, i] = winning_value(winner, actor)
    if engine.call("label_restore") != saved:
        raise RuntimeError("The original trajectory was not restored")
    return labels


def collect(roots, cards, args, target):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    examples, ranker = SearchExamples(profiles), JointPolicy(profiles)
    rotom = rotomai_opponent.load_policy(args.source, args.runtime, args.parser_runtime, "awr")
    counts, rows = Counter(), []
    began = perf_counter()
    with Showdown(counterfactual_labels=True) as engine:
        for root in roots:
            pool, first, actual = sample_game(cards, root)
            style = TREATMENTS[root % len(TREATMENTS)]
            for leg, (actor, foe) in enumerate((SEATS, SEATS[::-1])):
                def make(own):
                    enemy = (rotomai_opponent.RotomCourse(rotom, args.parser_source, args.parser_runtime, profiles)
                             if style == "rotomai-awr" else opponent(profiles, style))
                    return {actor: opponent(profiles, own), foe: enemy}

                rollin = OWN_STYLES[(root // len(TREATMENTS) + leg) % len(OWN_STYLES)]
                policies = make(rollin)
                rosters = _draft(pool, first, lambda seat, decision: policies[seat](decision))
                evidence = {"proposal_seats": [foe], "pivot_seat": foe} if style == "rotomai-awr" else {}
                reply = engine.call("start", format=FORMAT, rosters=rosters, seed=actual, **evidence)
                rng = Random(f"population-panel-v1/{root}/{leg}")
                taken, reviewed = [], set()
                for _ in range(500):
                    if reply["ended"]:
                        break
                    player_view = views(reply).get(actor)
                    if player_view is None or player_view[0].phase != BATTLE or len(player_view[0].actions) < 2:
                        reply = advance(engine, reply, policies)
                        continue
                    decision, _ = player_view
                    policy = policies[actor]
                    chosen = policy.rank(decision)[0][0]
                    ranker.history = policy.history
                    features, menu = examples.encode_menu(decision, ranker)
                    turn = decision.observation["turn"]
                    window = 0 if turn <= 2 else 1 if turn <= 5 else 2
                    forced = not all(decision.observation["active"])
                    if chosen in menu:
                        index = menu.index(chosen)
                        labels = np.full((len(features[-1]), args.draws), -1., dtype=np.float32)
                        if len(menu) >= 3 and window not in reviewed:
                            samples = [tuple(rng.randrange(65536) for _ in range(4)) for _ in range(args.draws)]
                            if tuple(actual) in samples or len(set(samples)) != len(samples):
                                raise RuntimeError("The branch draws must be unique and independent of the actual battle")
                            indices = alternatives(menu, index)[:3]
                            history = {seat: current.history.snapshot() for seat, current in policies.items()
                                       if isinstance(current, JointPolicy)}
                            labels = compare(engine, reply, actor, make, history, menu, indices, samples)
                            reviewed.add(window)
                            counts[WINDOWS[window]] += 1
                            counts["labeled_positions"] += 1
                            counts["terminal_continuations"] += len(indices) * len(samples)
                            counts["discordant_positions"] += int(np.ptp(labels[indices].mean(axis=1)) > 0)
                        taken.append((*features, index, labels, turn, forced))
                    else:
                        counts["outside_menu"] += 1
                    reply = advance(engine, reply, policies, override=(actor, chosen))
                if not reply["ended"]:
                    raise RuntimeError("A roll-in exceeded 500 requests")
                outcome = winning_value(reply["winner"], actor)
                for *features, action, labels, turn, forced in taken:
                    mean = labels.mean(axis=1)
                    rows.append((*features, action, action, outcome, mean, root * 4 + 3 * leg, turn, forced,
                                 np.zeros_like(mean), mean >= 0, labels, TREATMENTS.index(style)))
                counts["games"] += 1
                counts[style] += 1
                counts[f"rollin/{rollin}"] += 1
    report = dict(counts, rows=len(rows), worker_seconds=perf_counter() - began)
    floats = {"state", "actions", "mons", "outcome", "branches", "search", "terminal_draws"}
    booleans = {"legal", "forced", "scored"}
    data = {name: np.asarray(column, dtype=np.float32 if name in floats else np.bool_ if name in booleans else np.int32)
            for name, column in zip(FIELDS, zip(*rows, strict=True), strict=True)}
    partial = target.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, **data, metadata=dumps(report))
    partial.replace(target)
    return report


def input_files(args):
    parser = vgc_bench_observation.parser_fingerprints(args.parser_source, args.parser_runtime)
    runtime = rotomai_opponent.runtime_fingerprints(args.source, args.runtime)
    return {"source": digest(Path(__file__)), "parser": parser, "runtime": runtime,
            "actor_sha256": digest(args.source / rotomai_opponent.WEIGHTS["awr"][0])}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--parser-source", type=Path, required=True)
    cli.add_argument("--parser-runtime", type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--pools", type=int, required=True)
    cli.add_argument("--draws", type=int, default=8)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--prior-workspace", type=Path, action="append", default=[])
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if (args.output / "completed.json").exists() or args.pools < 3 or args.workers < 1 or args.draws < 2 or args.draws % 2:
        cli.error("Use an incomplete output, three or more pools and an even number of draws")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pools))
    identities = pools_for(cards, roots)
    locked = {"pools": identities, "catalog": fingerprint(cards), "draws": args.draws, "inputs": input_files(args),
              "treatments": list(TREATMENTS), "continuations": list(OWN_STYLES), "windows": list(WINDOWS)}
    registration = args.output / "pools.json"
    if registration.exists():
        if read(registration) != locked:
            raise ValueError("Resume parameters do not match the saved pool manifest")
    else:
        reserved = search_selfplay.reserved_pools(cards, args.prior_workspace, ())
        if len(set(identities.values())) != len(roots) or not reserved.isdisjoint(identities.values()):
            raise ValueError("The new population panel must use unused card pools")
        save(registration, locked)
    began = perf_counter()
    totals, missing = Counter(), []
    for index in range(0, len(roots), SHARD_POOLS):
        targets = roots[index:index + SHARD_POOLS]
        shard = args.output / f"{targets[0]}.npz"
        if shard.exists():
            with np.load(shard, allow_pickle=False) as contents:
                info = loads(str(contents["metadata"].item()))
                if info["games"] != 2 * len(targets) or set(contents["root"] // 4) != set(targets):
                    raise ValueError("The saved shard does not match its registered pools")
                totals.update(info)
        else:
            missing.append((targets, shard))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(collect, targets, cards, args, shard): shard for targets, shard in missing}
        failed = []
        for task in as_completed(jobs):
            try:
                totals.update(task.result())
            except Exception as error:
                failed.append((jobs[task].name, str(error)))
                print(failed[-1], flush=True)
            else:
                print(int(totals["games"]), int(totals["terminal_continuations"]), flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} shards still need to be collected")
    if totals["games"] != len(roots) * 2 or input_files(args) != locked["inputs"]:
        raise RuntimeError("Incomplete population panel or changed inputs")
    save(args.output / "completed.json", {"counts": dict(totals), "seconds": perf_counter() - began})


if __name__ == "__main__":
    main()
