"""Compare a confirmed reply counter against the frozen search on fresh paired pools."""

import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from .. import lab85, quicksilver80
from ..research_ai85 import study
from . import reply_guard
from .abra_opponent import ABRA, AbraCourse, AbraEngine, fingerprints
from .terminal_gate_audit import digest


ARMS = dict.fromkeys(("frozen", "reply-guard"), (False, False, False))
BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot


def evaluate(root, cards, rival, args, arm, spec, *, fixtures):
    previous_play, previous_opponent = lab85.play, lab85.opponent

    def play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate):
        with ExitStack() as stack:
            if arm == "reply-guard":
                stack.enter_context(reply_guard.attach(candidate.battle))
            result = previous_play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate)
        if isinstance(opponent, AbraCourse):
            result["external_policy"] = dict(opponent.metrics)
        return result

    with ExitStack() as stack:
        if rival == ABRA:
            engine = stack.enter_context(AbraEngine(fixtures.abra_source))

            def opponent(name, seed, profiles, pivot):
                if name == ABRA:
                    return AbraCourse(engine, fixtures.parser_source, fixtures.parser_runtime, cards, profiles)
                return previous_opponent(name, seed, profiles, pivot)

            stack.enter_context(patch.object(lab85, "opponent", opponent))
        stack.enter_context(patch.object(lab85, "play", play))
        return BASE_EVALUATE(root, cards, rival, args, "frozen", spec)


def snapshot(args, cards, spec, *, fixtures):
    result = BASE_SNAPSHOT(args, cards, spec) | {
        "reply_guard": {"files": {str(path): digest(path) for path in (Path(__file__), Path(reply_guard.__file__))},
                        "search_budget": "existing clock and reply width"}}
    if ABRA in args.opponents:
        if any(path is None for path in (fixtures.abra_source, fixtures.parser_source, fixtures.parser_runtime)):
            raise ValueError("The ABRA opponent requires the reviewed source and public parser")
        result["abra"] = fingerprints(fixtures.abra_source, fixtures.parser_source, fixtures.parser_runtime)
    return result


if __name__ == "__main__":
    options = argparse.ArgumentParser(add_help=False)
    for name in ("abra-source", "parser-source", "parser-runtime"):
        options.add_argument(f"--{name}", type=Path)
    fixtures, remaining = options.parse_known_args()
    sys.argv[1:] = remaining
    with (
        patch.object(quicksilver80, "GENERALIZATION", (*quicksilver80.GENERALIZATION, ABRA)),
        patch.object(study, "ARMS", ARMS),
        patch.object(study, "evaluate_arm", partial(evaluate, fixtures=fixtures)),
        patch.object(study, "snapshot", partial(snapshot, fixtures=fixtures)),
    ):
        study.main()
