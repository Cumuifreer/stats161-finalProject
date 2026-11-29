"""Reconstruct plausible reply menus before using recorded moves as supervision."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ..draft_last_pick import other
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..features import BattleEncoder
from ..search import _key
from ..sim import SEATS, fingerprint
from . import response_coverage
from .terminal_gate_audit import digest


def menu_distribution(planner, distributions, menu):
    experts = planner._expert_weights(distributions)
    mass = Counter()
    for name, values in distributions.items():
        for action, weight in values.items():
            mass[action] += experts[name] * weight
    scores = np.asarray([mass[_key(action)] for action in menu], dtype=np.float64)
    if scores.sum() <= 0.:
        raise ValueError("A reconstructed reply menu has no original probability mass")
    return scores / scores.sum()


def public_menus(planner, decision, seat, evidence, encoder):
    turn, foe, events = decision.observation["turn"], other(seat), evidence["events"]
    planner._observe(turn, events, foe)
    planner.cursor = (turn, len(events))
    rosters = {seat: planner.our_roster, foe: planner.joint.history.opponent_roster}
    expected = {_key(action) for action in decision.actions}
    worlds = []
    for i, (team, weight) in enumerate(planner._deployments(foe, events)[:planner.worlds]):
        result = planner._world(decision, seat, foe, evidence, rosters, team, i, expected, perf_counter() + 2.)
        if result is None:
            continue
        (_, original, _), experts = result
        planner.pending[team] = weight, experts
        enemy = planner.proxy.observed
        history = response_coverage.public_history(rosters[seat], seat, events)
        encoded = encoder.encode(enemy, history=history)
        menu = [enemy.actions[j] for j in encoded.action_indices]
        if len(menu) != len(enemy.actions) or len(set(map(_key, menu))) != len(menu):
            raise ValueError("The reply encoder must preserve all distinct legal actions")
        prior = menu_distribution(planner, experts, menu)
        worlds.append((encoded.state, encoded.actions, weight, prior, list(map(_key, menu)), list(map(_key, original))))
    return worlds


def pack(path, rows):
    roots, turns, worlds = zip(*rows, strict=True)
    world_edges = np.cumsum([0, *map(len, worlds)], dtype=np.int64)
    flat = [part for group in worlds for part in group]
    state, actions, weight, prior, target, original = zip(*flat, strict=True)
    action_edges = np.cumsum([0, *map(len, actions)], dtype=np.int64)
    widths = np.full((len(flat), 7), -1, dtype=np.int16)
    for i, order in enumerate(original):
        widths[i, :len(order)] = order
    with path.open("xb") as stream:
        np.savez_compressed(stream, roots=np.asarray(roots, dtype=np.int64), turns=np.asarray(turns, dtype=np.int8),
                            world_edges=world_edges, action_edges=action_edges, state=np.asarray(state, dtype=np.float16),
                            action=np.concatenate([np.asarray(block, dtype=np.float16) for block in actions]),
                            weight=np.asarray(weight, dtype=np.float32), prior=np.concatenate(prior).astype(np.float32),
                            target=np.asarray(target, dtype=np.int16), original=widths)
    return {"rows": len(roots), "worlds": len(flat), "actions": int(action_edges[-1]), "sha256": digest(path)}


def collect(tasks, cards, ace, output, window):
    opts = SimpleNamespace(ace_trainer=ace, full_legal_reply_net=None, reply_net=None, abra_source=None)
    encoder = None
    rows, counts = [], Counter()

    def assess(planner, decision, seat, evidence, *unused):
        nonlocal encoder
        if encoder is None:
            encoder = BattleEncoder(planner.profiles)
        return public_menus(planner, decision, seat, evidence, encoder)

    def observe(ignored, root, rival, turn, actual, worlds, arms):
        action = _key(actual)
        counts["simultaneous_positions"] += 1
        counts["public_worlds"] += len(worlds)
        samples = []
        for state, actions, weight, prior, keys, original in worlds:
            labels = {key: i for i, key in enumerate(keys)}
            target = labels.get(action, -1)
            order = [labels[key] for key in original]
            samples.append((state, actions, weight, prior, target, order))
        if not any(sample[-2] >= 0 for sample in samples):
            counts["target_outside_public_worlds"] += 1
            return
        rows.append((root, turn, samples))

    games = [(None, g["root"], None, g["opponent"], g) for g in tasks]
    with (patch.object(response_coverage, "assess", assess), patch.object(response_coverage, "observe_moves", observe),
          patch.object(response_coverage, "MOVING_WINDOW", window)):
        _, replay = response_coverage.run(games, cards, opts, ("current",))
    counts.update(replay)
    if not rows or counts["games_replayed"] != len(games):
        raise ValueError("The public reply replay lost games or supervision")
    first = tasks[0]
    path = output / f"menu-{first['root']}-{first['actor']}-{first['control']}.npz"
    summary = pack(path, rows)
    return path.name, summary, counts


def registered_games(folder, registration, completed):
    pools = registration["pools"]
    if completed["pools"] != pools or completed["full_games"] != 4 * len(pools):
        raise ValueError("The full-match corpus is incomplete")
    seen, tasks = set(), []
    for name, facts in sorted(completed["files"].items()):
        path = folder / name
        games = read(path)
        if digest(path) != facts["sha256"] or len(games) != facts["games"]:
            raise ValueError("A full-match trace changed")
        for game in games:
            key = (str(game["root"]), game["actor"], game["control"])
            if key in seen or game["opponent"] != registration["opponent"]:
                raise ValueError("Duplicate or mismatched traces")
            seen.add(key)
            tasks.append(game)
    expect = {(root, seat, control) for root in pools for seat in SEATS for control in registration["controls"]}
    if seen != expect:
        raise ValueError("The registered pools did not fill both seats and both controls")
    return tasks


def run(args):
    if args.output.exists() or args.workers < 1:
        raise ValueError("Use a fresh corpus output and positive worker count")
    cards = read(CATALOG)
    reg, done = (read(args.traces / name) for name in ("registration.json", "completed.json"))
    design = read(args.design)
    spec = next(part for part in design["cohorts"] if part["name"] == args.traces.name)
    if reg["opponent"] != spec["opponent"] or len(reg["pools"]) != spec["pools"] or reg["fold"] != spec["fold"]:
        raise ValueError("The trace cohort differs from the registered experimental design")
    tasks = registered_games(args.traces, reg, done)
    inputs = {str(path): digest(path) for path in (args.design, Path(__file__), Path(response_coverage.__file__),
              *(args.traces / key for key in ("registration.json", "completed.json")))}
    save(args.output / "registration.json", {"pools": reg["pools"], "opponent": reg["opponent"], "fold": reg["fold"],
         "validation_roots": reg["validation_roots"], "inputs": inputs, "catalog": fingerprint(cards), "api_attempts": 0})
    counts, files = Counter(), {}
    start = perf_counter()
    for name, facts, events in parallel(collect, tasks, args.workers, cards, args.ace_trainer, args.output, design["window"]):
        files[name] = facts
        counts.update(events)
        print(f"Encoded {counts['games_replayed']}/{len(tasks)} replayed games", flush=True)
    if any(digest(Path(path)) != sha for path, sha in inputs.items()):
        raise RuntimeError("The protocol adapter was changed during replay")
    save(args.output / "completed.json", {"files": files, "counts": dict(counts), "wall_seconds": perf_counter() - start,
                                         "original_games": len(tasks), "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("traces", "design", "ace-trainer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    run(parser.parse_args())
