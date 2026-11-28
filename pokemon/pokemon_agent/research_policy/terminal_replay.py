"""Label alternatives at recorded frozen search decisions from unsealed development games."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from ..battle_league import configure_torch
from ..battle_value import opponent
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..game import BATTLE, PREVIEW
from ..joint import BattleHistory, JointPolicy
from ..research_learn80.distill_search import SearchExamples
from ..sim import FORMAT, SEATS, Showdown, fingerprint
from ..tactics import load_card_profiles
from .tactical_matches import roles
from .terminal_gate_audit import digest
from .terminal_panel import terminal, views, winning_value


CONTINUATIONS = ("joint", "forecast-replies")
WINDOWS = ("opening", "middle", "late")
ALTERNATIVES = 4
ROLE_NAMES = ("pressure", "protect", "pivot", "speed", "disrupt")


def development_games(sources, cards):
    known, games, locks = set(), [], {}
    trace_notes = {}
    for path in sources:
        registration = path / "registration.json"
        report = path / "matches.json"
        spec = read(registration)
        frozen = spec["frozen"]
        if frozen["blind"] is not False or spec["max_api_attempts"] != 0 or frozen["catalog"] != fingerprint(cards):
            raise ValueError("Only registered, offline development games can supply training positions")
        locked, records = spec["pools"], read(report)["records"]["frozen"]
        if set(locked) != set(records) or not known.isdisjoint(locked.values()):
            raise ValueError("Duplicate or unreported development pools")
        known.update(locked.values())
        locks[str(path)] = {f.name: digest(f) for f in (registration, report)}
        note = trace_notes[str(path)] = {
            "rule": frozen.get("training_observations", {}).get("trace", "losses and periodically sampled wins"),
            "missing": 0,
        }
        for rival in frozen["opponents"]:
            for root, group in records.items():
                pair = group[rival]
                if len(pair) != 2 or {game["actor"] for game in pair} != set(SEATS):
                    raise ValueError("Incomplete seat swap in training prefix")
                for game in pair:
                    if game["trace"]:
                        games.append((len(games), root, locked[root], rival, game))
                    else:
                        note["missing"] += 1
        if frozen.get("training_observations") and note["missing"]:
            raise ValueError("A registered full-trajectory source omitted a Battle trace")
    return games, locks, trace_notes


def alternatives(menu, baseline):
    tags = roles(menu[baseline])
    different = [index for index, action in enumerate(menu) if index != baseline and roles(action) != tags]
    prioritized = [baseline]
    for tag in ("pivot", "protect", "speed", "disrupt"):
        candidate = next((i for i in different if tag in roles(menu[i]) - tags), None)
        if candidate is not None and candidate not in prioritized:
            prioritized.append(candidate)
    return list(dict.fromkeys((*prioritized, *range(len(menu)))))[:ALTERNATIVES]


def compare(engine, reply, seat, policies, profiles, options, seeds):
    root = engine.call("label_root")
    if root != reply:
        raise RuntimeError("Saving the root altered the public observations")
    outcomes = np.empty((len(options), len(CONTINUATIONS), len(seeds)), dtype=np.float32)
    enemy = next(other for other in SEATS if other != seat)
    for i, action in enumerate(options):
        for j, name in enumerate(CONTINUATIONS):
            for k, seed in enumerate(seeds):
                restored = engine.call("label_restore", seed=seed)
                if restored != root:
                    raise RuntimeError("Restoring the root altered the current player requests")
                continuation = {seat: JointPolicy(profiles), enemy: opponent(profiles, name)}
                for player, policy in continuation.items():
                    policy.history = BattleHistory.from_snapshot(policies[player].history.snapshot())
                outcomes[i, j, k] = winning_value(terminal(engine, restored, continuation, (seat, action)), seat)
    if engine.call("label_restore") != root:
        raise RuntimeError("The recorded trajectory failed to restore")
    return outcomes


def replay(engine, encoder, cards, profiles, assigned, draws, counts):
    index, root, pool, rival, game = assigned
    actor, trace = game["actor"], iter(game["trace"])
    policies = {seat: JointPolicy(profiles) for seat in SEATS}
    rosters = {seat: [cards[card] for card in game["roster"][seat]] for seat in SEATS}
    rng = Random(f"terminal-replay-v1/{pool}/{rival}/{actor}")
    saved, labeled = [], set()
    reply = engine.call("start", format=FORMAT, rosters=rosters, seed=game["battle_seed"])
    for _ in range(500):
        if reply["ended"]:
            break
        if not reply["views"]:
            raise RuntimeError("A running replay has no pending player requests")
        for seat, (decision, _) in views(reply).items():
            policy = policies[seat]
            policy.observe(decision)
            if decision.phase == PREVIEW:
                action = decision.validate(game["lineups"][seat])
            else:
                event = next(trace, None)
                turn = decision.observation["turn"]
                if decision.phase != BATTLE or not event or (event["seat"], event["turn"]) != (seat, turn):
                    raise ValueError(f"Trace drift at {root}/{actor}/{rival}")
                action = decision.validate(event["action"])
                if seat == actor and len(decision.actions) > 1:
                    features, menu = encoder.encode_menu(decision, policy)
                    group = 0 if turn <= 2 else 1 if turn <= 5 else 2
                    if action in menu:
                        anchor = menu.index(action)
                        branch = np.full((len(features[-1]), len(CONTINUATIONS), draws), -1., dtype=np.float32)
                        if group not in labeled:
                            choices = alternatives(menu, anchor)
                            seeds = [tuple(rng.randrange(65536) for _ in range(4)) for _ in range(draws)]
                            if len(set(seeds)) != len(seeds) or tuple(game["battle_seed"]) in seeds:
                                raise RuntimeError("Counterfactual draws must be new and paired across the menu")
                            branch[choices] = compare(engine, reply, actor, policies, profiles,
                                                      [menu[i] for i in choices], seeds)
                            labeled.add(group)
                            counts[WINDOWS[group]] += 1
                            counts["branch_games"] += len(choices) * len(CONTINUATIONS) * draws
                            counts["discordant_positions"] += int(np.ptp(branch[choices].mean(axis=(1, 2))) > 0)
                        role_mask = [sum(1 << ROLE_NAMES.index(tag) for tag in roles(move)) for move in menu]
                        role_mask.extend([0] * (len(features[-1]) - len(role_mask)))
                        saved.append((*features, index, int(root), turn, group, anchor, branch, role_mask))
                    else:
                        counts["outside_menu"] += 1
                policy.record(decision, action)
            reply = engine.call("choose", seat=seat, action=action)
    if not reply["ended"] or reply["winner"] != game["winner"] or next(trace, None) is not None:
        raise ValueError(f"Original battle outcome did not replay at {root}/{actor}/{rival}")
    counts["verified_games"] += 1
    return saved


def collect(jobs, cards, draws):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    encoder = SearchExamples(profiles)
    indexed = {card["card_id"]: card for card in cards}
    rows, counts = [], Counter()
    with Showdown(counterfactual_labels=True) as engine:
        for job in jobs:
            rows.extend(replay(engine, encoder, indexed, profiles, job, draws, counts))
    return rows, counts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sources", nargs="+", type=Path, required=True)
    cli.add_argument("--draws", type=int, default=6)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() or args.workers < 1 or args.draws < 2:
        cli.error("Require fresh output and at least two independent draw seeds")
    cards = read(CATALOG)
    games, sources, trace_notes = development_games(args.sources, cards)
    if not games:
        raise ValueError("The registered development runs contain no archived traces")
    plan = {"sources": sources, "source_sha256": digest(Path(__file__)), "draws": args.draws,
            "continuations": CONTINUATIONS, "windows": WINDOWS, "action_roles": ROLE_NAMES,
            "source_trace_policies": trace_notes,
            "games": [{"id": i, "root": root, "pool": pool, "rival": rival, "seat": game["actor"]}
                      for i, root, pool, rival, game in games]}
    save(args.output / "registration.json", plan)
    started = perf_counter()
    material, totals = [], Counter()
    for rows, counts in parallel(collect, games, args.workers, cards, args.draws):
        material.extend(rows)
        totals.update(counts)
        print(dict(totals), flush=True)
    if len(games) != totals["verified_games"] or any(digest(Path(path) / name) != value
            for path, files in sources.items() for name, value in files.items()):
        raise RuntimeError("Original games changed or could not be replayed")
    material.sort(key=lambda row: row[5])
    fields = ("state", "actions", "cards", "mons", "legal", "episode", "root", "turn", "window",
              "anchor", "draws", "action_roles")
    floats = {"state", "actions", "mons", "draws"}
    with (args.output / "replay.npz").open("xb") as stream:
        np.savez_compressed(stream, **{
            key: np.asarray(column, dtype=np.float32 if key in floats else np.bool_ if key == "legal" else np.int32)
            for key, column in zip(fields, zip(*material, strict=True), strict=True)})
    save(args.output / "completed.json", {"counts": dict(totals), "rows": len(material),
         "wall_seconds": perf_counter() - started, "data_sha256": digest(args.output / "replay.npz")})


if __name__ == "__main__":
    main()
