"""Isolate the mixed strategy computed from the existing search payoff matrices."""

import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch

from .. import lab85, quicksilver80
from ..research_ai85 import study
from . import belief_matrix
from .abra_opponent import ABRA, AbraCourse, AbraEngine, fingerprints
from .terminal_gate_audit import digest


ARMS = dict.fromkeys(("frozen", "belief-matrix"), (False, False, False))
BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot


def evaluate(root, cards, rival, args, arm, spec, *, fixtures):
    previous_play, previous_opponent = lab85.play, lab85.opponent

    def play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate):
        with ExitStack() as stack:
            if arm == "belief-matrix":
                # This is a separate policy stream, unrelated to Showdown's RNG.
                rng = Random(f"belief-matrix-policy-v1/{seed}/{seat}/{enemy}")
                stack.enter_context(belief_matrix.attach(candidate.battle, rng))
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
        "belief_matrix": {"files": {str(path): digest(path) for path in
                                    (Path(__file__), Path(belief_matrix.__file__))},
                          "search_budget": "existing completed depth-two branches and original turn clock",
                          "policy_rng": "separate stream sampled independently of simulator RNG"}}
    if ABRA in args.opponents:
        if any(path is None for path in (fixtures.abra_source, fixtures.parser_source, fixtures.parser_runtime)):
            raise ValueError("The ABRA opponent requires reviewed public fixtures")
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
