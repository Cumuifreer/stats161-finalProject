"""Measure action changes caused by the reply prior against replies observed in replay."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ..draft_last_pick import other
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..features import BattleEncoder
from ..planning_refine import mix_replies, robust_scores
from ..public_planning import _diverse, _ordered
from ..search import _key
from ..search85 import weighted_advantages
from ..sim import fingerprint
from ..tactics import tactical_actions
from . import response_coverage
from .battle_finalist_matrix import BRIDGE, MatrixWorker
from .reply_guard import draw_seeds
from .reply_public_data import menu_distribution, registered_games
from .reply_public_runtime import ReplyReview, lock
from .terminal_gate_audit import digest


def best(scores, edge):
    index = int(np.argmax(scores))
    return index if scores[index] >= edge else 0


def crop(actions, weights, width):
    count = min(width, len(actions))
    mass = sum(weights[:count])
    if mass <= 0:
        raise ValueError("The current search must give mass to at least one reply")
    return actions[:count], [value / mass for value in weights[:count]]


def joint_scores(planner, world, seat, ours, base, changed, seeds, counts):
    # The union lets both priors share exactly the same simulations per action.
    union = list({_key(action): action for action in (*base[0], *changed[0])}.values())
    reply = planner.worker.call("evaluate", seat=seat, world=world, ours=ours, replies=union, seeds=seeds,
                               planning=2, interaction=planner.interaction, spread_hp=True, budget_ms=2100)
    if "matrix" not in reply:
        counts["short_failure"] += 1
        return None
    matrix = np.asarray(reply["matrix"], dtype=float)
    if matrix.shape != (len(ours), len(union), len(seeds)) or not np.isfinite(matrix).all():
        raise ValueError("The shared short matrix failed its registered shape")
    counts["short_paths"] += matrix.size
    indices = {_key(action): i for i, action in enumerate(union)}
    scores = [robust_scores(matrix[:, [indices[_key(a)] for a in actions]], weights)
              for actions, weights in (base, changed)]
    return scores, len(set(map(_key, base[0])) & set(map(_key, changed[0]))) / len(union)


def assess(planner, decision, seat, evidence, encoder, review, design, counts):
    foe, events = other(seat), evidence["events"]
    turn = decision.observation["turn"]
    planner._observe(turn, events, foe)
    planner.cursor = turn, len(events)
    rosters = {seat: planner.our_roster, foe: planner.joint.history.opponent_roster}
    expected = {_key(a) for a in decision.actions}
    tactical = tactical_actions(decision, card_profiles=planner.profiles)
    own = _diverse(_ordered(tactical), design["own_width"])
    if len(own) < 2:
        counts["insufficient_own_menu"] += 1
        return None
    history = response_coverage.public_history(rosters[seat], seat, events)
    draw = draw_seeds(seat, events, "decision-leverage-v1-select", design["public_draws"])
    worlds, call = [], planner.worker.call

    for number, (team, weight) in enumerate(planner._deployments(foe, events)[:planner.worlds]):
        request = None

        def capture(command, **payload):
            nonlocal request
            if command == "prepare":
                request = payload
            return call(command, **payload)

        with patch.object(planner.worker, "call", capture):
            setup = planner._world(decision, seat, foe, evidence, rosters, team, number, expected, perf_counter() + 2.)
        if setup is None:
            counts["world_reconstruction_missing"] += 1
            continue
        (_, replies, weights), experts = setup
        planner.pending[team] = weight, experts
        enemy = planner.proxy.observed
        features = encoder.encode(enemy, history=history)
        menu = [enemy.actions[j] for j in features.action_indices]
        if len(menu) != len(enemy.actions) or len(set(map(_key, menu))) != len(menu):
            raise ValueError("Both priors need the same distinct legal reply menu")
        prior = menu_distribution(planner, experts, menu)
        network = review.probabilities(features)
        share = design["mix_share"]
        mixed = {_key(action): (1 - share) * anchor + share * value
                 for action, anchor, value in zip(menu, prior, network, strict=True)}
        width = design["reply_width"]
        base = crop(replies, weights, width)
        adjusted = mix_replies(enemy, replies, weights, [mixed[_key(a)] for a in enemy.actions], 1., limit=width)
        compared = joint_scores(planner, number, seat, own, base, adjusted, draw, counts)
        if compared is None:
            continue
        scores, overlap = compared
        worlds.append({"weight": weight, "scores": scores, "overlap": overlap,
                       "request": request, "legal": {_key(a): a for a in menu},
                       "q_top": set(map(_key, base[0])), "l_top": set(map(_key, adjusted[0]))})
    if not worlds:
        counts["short_position_missing"] += 1
        return None
    counts["short_position_valid"] += 1
    weights = [world["weight"] for world in worlds]
    combined = [weighted_advantages([(world["weight"], world["scores"][arm]) for world in worlds]) for arm in (0, 1)]
    q, l = (best(values, planner.min_edge) for values in combined)
    if q == l:
        return None
    counts["disagreeing_windows"] += 1
    first, second = combined
    arms = [own[q], own[l]]
    summary = [first[q] - first[l], second[l] - second[q], first[q], second[l],
               max(weights) / sum(weights), sum(world["overlap"] for world in worlds) / len(worlds),
               float(turn), float(len(worlds)),
               float(arms[0]["slot_0"] != arms[1]["slot_0"]), float(arms[0]["slot_1"] != arms[1]["slot_1"])]
    return {"worlds": worlds, "arms": arms, "feature": summary, "turn": turn}


def label(terminal, result, actual, root, rival, design, fold, counts):
    # The recorded action enters only here, after both own choices were fixed.
    key = _key(actual)
    worlds = [world for world in result["worlds"] if key in world["legal"]]
    counts["q_covers_observed"] += any(key in world["q_top"] for world in worlds)
    counts["l_covers_observed"] += any(key in world["l_top"] for world in worlds)
    if not worlds:
        counts["no_legal_observed_reply"] += 1
        return None
    total = sum(world["weight"] for world in worlds)
    draws = design["held_terminal_draws_per_group" if fold == "held" else "training_terminal_draws_per_group"]
    visible = [(w["request"]["seat"], w["request"]["events"], w["request"]["lineups"]) for w in worlds]
    trials, mass = [], []
    for i, world in enumerate(worlds):
        for style in design["reference_styles"]:
            rng = Random(fingerprint(["reply-leverage-v1-reference", visible, i, style]))
            trials.extend({"world": i, "reply": world["legal"][key], "style": style,
                           "seed": [rng.randrange(65536) for _ in range(4)], "hp": .25 if j % 2 == 0 else .75}
                          for j in range(draws))
            mass.extend([world["weight"] / total / len(design["reference_styles"]) / draws] * draws)
    if len(set(tuple(trial["seed"]) for trial in trials)) != len(trials):
        raise ValueError("The independent terminal trials must not repeat a seed")
    answer = terminal.call("probe", setups=[world["request"] for world in worlds], trials=trials, options=result["arms"],
                           budget_ms=25000)
    if "reason" in answer:
        counts["terminal_" + answer["reason"]] += 1
        return None
    outcomes = answer["outcomes"]
    if len(outcomes) != len(trials) or answer["pairs"] != len(trials) or any(value not in (-1., -.5, 0., .5, 1.) for value in outcomes):
        raise ValueError("The paired terminal worker produced an invalid result")
    counts["terminal_paths"] += 2 * len(outcomes)
    counts["labelled_windows"] += 1
    return {"root": root, "rival": rival, "turn": result["turn"], "feature": result["feature"],
            "arms": result["arms"], "draws": outcomes, "weights": mass,
            "terminal_mean": sum(w * y for w, y in zip(mass, outcomes, strict=True)),
            "terminal_ms": sum(answer["elapsed"])}


def collect(jobs, cards, ace, design, fold):
    review = ReplyReview(Path(design["candidate_model"]))
    opts = SimpleNamespace(ace_trainer=ace, full_legal_reply_net=None, reply_net=None, abra_source=None)
    encoder = None
    selected = None
    included, rows, counts = [], [], Counter()
    with MatrixWorker() as terminal:
        terminal.call("configure", cards=cards)

        def evaluate(planner, decision, seat, evidence, *unused):
            nonlocal encoder, selected
            selected = None
            if encoder is None:
                encoder = BattleEncoder(planner.profiles)
            if getattr(planner, "_reply_leverage_reviewed", False):
                return []
            counts["tested_positions"] += 1
            selected = assess(planner, decision, seat, evidence, encoder, review, design, counts)
            if selected is not None:
                planner._reply_leverage_reviewed = True
            return []

        def observe(ignored, root, rival, turn, actual, worlds, arms):
            if selected is not None:
                included.append(root)
                result = label(terminal, selected, actual, root, rival, design, fold, counts)
                if result is not None:
                    rows.append(result)

        tasks = [(None, g["root"], None, g["opponent"], g) for g in jobs]
        with (patch.object(response_coverage, "assess", evaluate), patch.object(response_coverage, "observe_moves", observe),
              patch.object(response_coverage, "MOVING_WINDOW", max(design["turns"]))):
            _, replay = response_coverage.run(tasks, cards, opts, ("current",))
    counts.update(replay)
    if counts["games_replayed"] != len(jobs) or len(rows) != counts["labelled_windows"] or len(included) != counts["disagreeing_windows"]:
        raise RuntimeError("A source game or declared action disagreement was lost")
    return rows, counts


def run(args):
    if args.output.exists() or args.workers < 1:
        raise ValueError("Use a new decision-leverage output directory")
    design, cards = read(args.design), read(CATALOG)
    if design["turns"] != [1, 2, 3] or not design["one_window_per_game"] or design["mix_share"] != .2:
        raise ValueError("The registered replay uses one disagreement in the first three turns")
    base, pools, jobs, references = args.design.parent, {}, [], {}
    for spec in design[args.fold]:
        source = base / spec["cohort"]
        reg, done = (read(source / name) for name in ("registration.json", "completed.json"))
        task = registered_games(source, reg, done)
        if args.fold == "train":
            roots = [root for root in reg["pools"] if int(root) not in reg["validation_roots"]]
            used = set(sorted(roots)[:spec["first_pools"]])
            if len(used) != spec["first_pools"]:
                raise ValueError("Too few pre-registered source training pools")
        else:
            used = set(reg["pools"])
            if reg["fold"] != "held" or spec["opponent"] != reg["opponent"] or len(used) != spec["pools"]:
                raise ValueError("The held replay source differs from its design")
        chosen = {root: value for root, value in reg["pools"].items() if root in used}
        if not set(chosen.values()).isdisjoint(pools.values()):
            raise ValueError("A shared card pool appeared in different action-label cohorts")
        pools.update(chosen)
        jobs.extend(game for game in task if str(game["root"]) in used)
        references.update({str(source / name): digest(source / name) for name in ("registration.json", "completed.json")})
    if len(jobs) != 4 * len(pools):
        raise ValueError("The replay needs both seats and roll-in controls")
    implementation = Path(__file__).parent
    paths = [args.design, Path(__file__), Path(response_coverage.__file__), BRIDGE,
             implementation.parent / "search85.py", implementation.parent / "search.cjs",
             implementation.parent / "planning_rollout.cjs"]
    inputs = references | {str(path): digest(path) for path in paths} | lock(Path(design["candidate_model"]))["inputs"]
    save(args.output / "registration.json", {"pools": pools, "fold": args.fold, "inputs": inputs, "api_attempts": 0})
    start, counts, reports = perf_counter(), Counter(), {}
    for number, (rows, subtotal) in enumerate(parallel(collect, jobs, args.workers, cards, args.ace_trainer, design, args.fold)):
        counts.update(subtotal)
        target = args.output / f"batch-{number}.json"
        save(target, rows)
        reports[target.name] = {"sha256": digest(target), "rows": len(rows)}
        print(args.fold, dict(counts), flush=True)
    if any(digest(Path(path)) != sha for path, sha in inputs.items()) or counts["games_replayed"] != len(jobs):
        raise RuntimeError("A replay input changed or some games were not replayed")
    save(args.output / "completed.json", {"pools": pools, "counts": dict(counts), "batches": reports,
                                         "wall_seconds": perf_counter() - start, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("design", "ace-trainer", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--fold", choices=("train", "held"), required=True)
    parser.add_argument("--workers", type=int, required=True)
    run(parser.parse_args())
