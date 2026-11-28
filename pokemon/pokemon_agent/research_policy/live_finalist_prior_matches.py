"""Use fresh, swapped full matches to compare public terminal review and its shadow."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from .. import lab85, strength
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read
from ..game import BATTLE
from ..sim import fingerprint
from . import battle_finalists, battle_parallel_precision, live_finalist_prior, reply_guard_fixed_setup
from .live_finalist_capture import ActionLog, OPPONENTS
from .terminal_gate_audit import digest


ACTIVE = "public-terminal"
SHADOW = "public-terminal-shadow"
ARMS = ["frozen", SHADOW, ACTIVE]
FIXED_EVALUATE = reply_guard_fixed_setup.evaluate
FIXED_LOCK = reply_guard_fixed_setup.lock


def full_trace(play):
    def wrapped(experiment, catalog, root, seat, enemy, foe, indexed, candidate):
        original = strength.play_battle
        log = ActionLog()

        def route(engine, rosters, policies, seed, battle_seed, choose):
            command = engine.call

            def track(name, **payload):
                result = command(name, **payload)
                log.advance(name, result)
                return result

            def selected(player, decision, view):
                action = choose(player, decision, view)
                log.record(player, decision, action)
                return action

            with patch.object(engine, "call", track):
                return original(engine, rosters, policies, seed, battle_seed, selected)

        with patch.object(strength, "play_battle", route):
            result = play(experiment, catalog, root, seat, enemy, foe, indexed, candidate)
        trace_count = Counter(row["seat"] for row in log.trace)
        if trace_count != {player: counts[BATTLE] for player, counts in result["counts"].items()}:
            raise ValueError("The full action trace does not match the submitted Battle requests")
        return result | {"trace": log.trace}

    return wrapped


def evaluate(root, cards, rival, args, spec):
    with (
        patch.object(lab85, "play", full_trace(lab85.play)),
        patch.object(battle_finalists, "attach", live_finalist_prior.attach),
        patch.multiple(battle_parallel_precision, ParallelPrecision=live_finalist_prior.PriorPool,
                       ParallelTerminal=live_finalist_prior.PriorTerminal,
                       EXTRA_SECONDS=live_finalist_prior.EXTRA_SECONDS, TURN_LIMIT=live_finalist_prior.MAX_TURN),
        patch.object(reply_guard_fixed_setup, "PARALLEL_ARM", ACTIVE),
    ):
        return FIXED_EVALUATE(root, cards, rival, args, spec)


def method():
    return {"last_turn": live_finalist_prior.MAX_TURN, "extra_seconds": live_finalist_prior.EXTRA_SECONDS,
            "workers_per_game": live_finalist_prior.LANES, "terminal_margin": live_finalist_prior.TERMINAL_FLOOR,
            "mean_search_floor": live_finalist_prior.MEAN_SCORE_FLOOR,
            "worst_search_floor": live_finalist_prior.WORST_SCORE_FLOOR,
            "draws_per_style_and_world": 2, "styles": [0, 3], "maximum_accepted_changes_per_game": 1,
            "whole_batch_required": True, "ordinary_turns_only": True,
            "reply_inputs": "all confirmed hypotheses and original search reply distributions",
            "shadow_keeps_original_and_stops_after_first_supported_proposal": True}


def lock(args, cards, spec):
    config = read(args.design)
    panel = config["groups"][args.group]
    roots = range(args.seed, args.seed + args.pairs)
    if (method() != config["method"] or list(args.opponents) != panel["opponents"]
            or args.arms != config["arms"] or panel["pool_order_sha256"] != fingerprint(list(pools_for(cards, roots).values()))):
        raise ValueError("The runtime, arms or pools differ from the prior experiment design")
    args.finalist_parallel_precision = False
    try:
        inherited = FIXED_LOCK(args, cards, spec)
    finally:
        args.finalist_parallel_precision = True
    research = Path(__file__).parent
    paths = [args.design, Path(__file__), *(research / name for name in ("live_finalist_prior.py",
             "live_finalist_capture.py", "live_finalist_public_redraw.py", "battle_finalist_matrix.py",
             "battle_finalist_matrix_worker.cjs", "battle_parallel_precision.py", "battle_finalists.py")),
             *(research.parent / name for name in ("strength.py", "search.cjs", "planning_rollout.cjs",
                                                  "planning_interaction.cjs", "showdown.cjs"))]
    return inherited | {"public_terminal": {"method": method(), "inputs": {str(path): digest(path) for path in paths}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "ace-trainer", "quicksilver"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("abra-source", "parser-source", "parser-runtime", "lab-source", "lab-runtime"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--group", required=True)
    parser.add_argument("--prior-workspace", action="append", type=Path, default=[])
    args = parser.parse_args()
    panel = read(args.design)["groups"][args.group]
    args.opponents = panel["opponents"]
    if len(args.opponents) != 1 or any(opponent not in OPPONENTS for opponent in args.opponents):
        parser.error("Every panel must use one registered local opponent")
    for name in ("seed", "pairs", "workers"):
        setattr(args, name, panel[name])
    args.output = args.design.parent / args.group
    args.teacher = Path("checkpoints/research-learn80/preview-outcome-v1")
    args.finalist_parallel_precision = True
    args.preview_reserves = args.native_preview = args.opening_world_screen = False
    args.native_preview_cross_check = args.native_preview_six_worlds = False
    args.checkpoint = args.opponent_checkpoint = args.position_model = None
    with patch.multiple(reply_guard_fixed_setup, evaluate=evaluate, lock=lock, PARALLEL_ARM=ACTIVE, PARALLEL_SHADOW=SHADOW):
        reply_guard_fixed_setup.run(args)


if __name__ == "__main__":
    main()
