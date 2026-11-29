"""Qualify two terminal heads against their respective fixed-compute shadows."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from .. import lab85
from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import PREVIEW, ident
from ..pivot import PivotOpponent
from ..sim import SEATS, fingerprint
from . import battle_finalist_data as fixtures
from .battle_finalist_audit import check_match
from .battle_finalists import SCORE_MARGIN, finalize, native_options
from .live_finalist_capture import OPPONENTS, TURN_LIMIT
from .live_finalist_prior_matches import full_trace
from .paired_terminal_distribution_matches import DistributionReview
from .pikapro_league import shared_actions
from .pikapro_portable import machine_key, native, wheel
from .reply_guard_fixed_setup import BASE_EVALUATE, OpeningReplay
from .reply_guard_fixed_setup import lock as fixed_lock
from .terminal_gate_audit import digest


MODELS = ("12m", "100m")
ARMS = ["frozen", *(f"{size}-{arm}" for size in MODELS for arm in ("shadow", "active"))]
EXTRA_SECONDS = .22
WORST_MARGIN = .40


def method():
    return {"extra_seconds": EXTRA_SECONDS, "mean_floor": -SCORE_MARGIN, "worst_floor": -WORST_MARGIN,
            "threshold": DistributionReview.threshold, "last_turn": TURN_LIMIT, "max_proposals_per_game": 1,
            "review_scope": "ordinary turns after the original depth-2 confirmation",
            "comparison": "each model against its own compute-matched shadow and full frozen search",
            "minimum_seconds_left": 1, "max_decision_seconds": 50, "torch_threads_per_head": 1}


@contextmanager
def attach(battle, review, rl, allowed, catalog, counts):
    """Give both treatments the same additive time without taking time from search."""
    original_plan, original_score = battle._plan, battle._score
    confirms = []
    recording = done = False

    def score(world, seat, actions, seeds, deadline, depth):
        values = original_score(world, seat, actions, seeds, deadline, depth)
        if recording and depth == 2 and values is not None:
            confirms.append((world, actions, values))
        return values

    def plan(decision, seat, evidence, ranked, coarse):
        nonlocal recording, done
        if done or decision.observation["turn"] > TURN_LIMIT or evidence["force_switch"]:
            return original_plan(decision, seat, evidence, ranked, coarse)
        started = perf_counter()
        confirms.clear()
        recording = True
        try:
            chosen = original_plan(decision, seat, evidence, ranked, coarse)
        finally:
            recording = False
        finalized = finalize(chosen, confirms)
        if finalized is None:
            counts["missing_finalists"] += 1
            return chosen
        actions, scores = finalized
        usable = (scores.mean(0) >= -SCORE_MARGIN) & (scores.min(0) >= -WORST_MARGIN)
        if not usable[1:].any():
            counts["no_search_supported_alternative"] += 1
            return chosen
        now = perf_counter()
        clocks = [c for c in (decision.seconds_left, decision.bank_seconds_left, 50.) if c is not None]
        deadline = min(now + EXTRA_SECONDS, started + min(battle.move_budget + EXTRA_SECONDS, min(clocks) - 1.))
        if now + .018 >= deadline:
            counts["insufficient_clock"] += 1
            return chosen
        try:
            obs, indices = native_options(rl, allowed, catalog, battle.our_roster, seat, evidence, actions)
        except (KeyError, ValueError, IndexError, StopIteration):
            counts["projection_miss"] += 1
            return chosen
        inferred = perf_counter()
        counts["projection_us"] += round((inferred - now) * 1e6)
        if inferred >= deadline:
            counts["late_projection"] += 1
            return chosen
        values = review(obs, indices, scores, seat, None)
        measured = perf_counter()
        counts["inferred"] += 1
        counts["inference_us"] += round((measured - inferred) * 1e6)
        if measured >= deadline:
            counts["late_inference"] += 1
            return chosen
        revised = np.where(usable & np.isfinite(values), values - values[0], -np.inf)
        choice = int(revised.argmax())
        if choice == 0 or revised[choice] < review.threshold:
            return chosen
        validated = decision.validate(actions[choice])
        if perf_counter() >= deadline:
            counts["late_validation"] += 1
            return chosen
        done = True
        counts["proposed"] += 1
        if review.act:
            counts["changed"] += 1
            return validated
        return chosen

    with patch.multiple(battle, _plan=plan, _score=score):
        yield


def evaluate(root, cards, args, spec):
    original_play = full_trace(lab85.play)
    indexed_species = {ident(card["species"]): card for card in cards}
    openings = {}

    def capture(experiment, catalog, seed, seat, enemy, foe, indexed, candidate):
        result = original_play(experiment, catalog, seed, seat, enemy, foe, indexed, candidate)
        preview = candidate.preview
        openings[seat] = (deepcopy(result["roster"]), deepcopy(result["lineups"]),
                          deepcopy(preview.opposition_forecast),
                          deepcopy(getattr(preview.lead_prior, "agreement", None)))
        return result

    def replay(experiment, catalog, seed, seat, enemy, foe, indexed, candidate):
        rosters, lineups, forecast, agreement = openings[seat]
        other = next(player for player in SEATS if player != seat)
        actor = OpeningReplay(candidate, rosters[seat], lineups[seat], forecast, agreement)
        defender = OpeningReplay(foe, rosters[other], lineups[other])
        counts = Counter()
        with ExitStack() as stack:
            stack.enter_context(attach(candidate.battle, review, rl, allowed, indexed_species, counts))
            if isinstance(foe, PivotOpponent):
                choose_setup = foe.choose_setup

                def pivot_setup(decision):
                    choose_setup(decision)
                    return defender(decision)

                stack.enter_context(patch.object(foe, "choose_setup", pivot_setup))
            else:
                foe = defender
            result = original_play(experiment, catalog, seed, seat, enemy, foe, indexed, actor)
        return result | {"distribution_metrics": dict(counts)}

    with ExitStack() as stack:
        fixtures.opponent_patch(stack, args, cards)
        with patch.object(lab85, "play", capture):
            anchor, cpu = BASE_EVALUATE(root, cards, args.opponent, args, "frozen", spec)
        package, rl, _ = native(args.source, args.runtime)
        allowed = shared_actions(package.ActionSpace("gen9vgc"))
        games = {"frozen": anchor}
        # Alternate which size and which treatment runs first across pool blocks.
        sizes = MODELS if root % 2 == 0 else tuple(reversed(MODELS))
        treatments = ("shadow", "active") if root // 2 % 2 == 0 else ("active", "shadow")
        with patch.object(lab85, "play", replay):
            for size in sizes:
                review = DistributionReview(args.models[size], allowed, act=False)
                for arm in treatments:
                    review.act = arm == "active"
                    pair, elapsed = BASE_EVALUATE(root, cards, args.opponent, args, "frozen", spec)
                    games[f"{size}-{arm}"] = pair
                    cpu += elapsed
                del review
    references = {g["actor"]: g for g in anchor}
    for arm, pair in games.items():
        if len(pair) != 2 or {g["actor"] for g in pair} != set(SEATS):
            raise ValueError("Both seats must complete each treatment")
        for game in pair:
            check_match(references[game["actor"]], game)
            counts = game.get("distribution_metrics", {})
            if counts.get("proposed", 0) not in (0, 1) or counts.get("changed", 0) != (
                counts.get("proposed", 0) if arm.endswith("-active") else 0
            ):
                raise ValueError("A model diverged from the matched review contract")
    return {arm: games[arm] for arm in ARMS}, cpu


def lock(args, cards, spec, design):
    models = [(path, path.parent / "config.json") for path in args.models.values()]
    files = [args.design, Path(__file__), *(path for pair in models for path in pair)]
    files.extend(Path(__file__).with_name(f"{name}.py") for name in (
        "battle_finalists", "paired_terminal_distribution", "paired_terminal_distribution_matches",
        "paired_terminal_distribution_transfer", "live_finalist_prior_matches", "pikapro_matches",
        "pikapro_portable", "battle_finalist_data"))
    locked = {str(path): digest(path) for path in files}
    if any(locked[str(args.models[name])] != design["models"][name]["sha256"] for name in MODELS):
        raise ValueError("The registered model file changed")
    return fixed_lock(args, cards, spec) | {"distribution_qualification": {"inputs": locked,
            "method": method(), "native_wheel_sha256": wheel(args.source, machine_key())["sha256"]}}


def run(args):
    design = read(args.design)
    panel = design["groups"][args.group]
    args.opponent = panel["opponent"]
    args.opponents, args.arms, args.deepseek = [args.opponent], ARMS, None
    args.teacher = args.lineup = fixtures.DRAFT
    args.checkpoint = args.opponent_checkpoint = args.position_model = None
    args.opening_world_screen = args.preview_reserves = args.native_preview = False
    args.pairs, args.workers = panel["pairs"], panel["workers"]
    args.models = {name: Path(design["models"][name]["path"]) for name in MODELS}
    output = args.design.parent / args.group
    if (output.exists() or min(args.pairs, args.workers) < 1 or args.opponent not in OPPONENTS
            or design["arms"] != ARMS or design["method"] != method() or design["max_api_attempts"] != 0):
        raise ValueError("Use a fresh group with its registered course, treatments and budget")
    cards, spec = read(CATALOG), read(fixtures.SPEC)
    pools = pools_for(cards, range(panel["seed"], panel["seed"] + args.pairs))
    if (len(set(pools.values())) != len(pools) or fingerprint(list(pools.values())) != panel["pool_order_sha256"]
            or any(not used_pools(cards, scope).isdisjoint(pools.values())
                   for scope in (Path("."), *args.prior_workspace))):
        raise ValueError("The group requires distinct untouched registered pools")
    frozen = lock(args, cards, spec, design)
    save(output / "registration.json", {"pools": pools, "frozen": frozen, "max_api_attempts": 0,
         "stage": "development qualification with fixed Draft/Preview and two matched CPU shadows"})
    records = {arm: {} for arm in ARMS}
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        pending = {executor.submit(evaluate, int(root), cards, args, spec): root for root in pools}
        try:
            for task in as_completed(pending):
                root = pending[task]
                block, cpu = task.result()
                for arm, pair in block.items():
                    records[arm][root] = {args.opponent: pair}
                save(output / "batches" / f"{root}.json", block | {"python_cpu": cpu})
                counts = [sum(g["winner"] == g["actor"] for g in block[arm]) for arm in ARMS]
                print(f"{args.group} pool {root} seat wins {counts}", flush=True)
        except BaseException:
            for task in pending:
                task.cancel()
            raise
    if lock(args, cards, spec, design) != frozen:
        raise RuntimeError("The registered qualification inputs changed")
    save(output / "matches.json", {"pools": pools, "records": records, "wall_seconds": perf_counter() - started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "ace-trainer", "quicksilver", "source", "runtime"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("abra-source", "parser-source", "parser-runtime", "lab-source", "lab-runtime"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--group", required=True)
    parser.add_argument("--prior-workspace", action="append", type=Path, default=[])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
