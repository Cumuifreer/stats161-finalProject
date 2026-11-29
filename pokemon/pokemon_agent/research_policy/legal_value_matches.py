"""Run complete, equal-clock matches with a value model on the actual finalists."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from .. import lab85, quicksilver80
from ..battle_league import configure_torch, load_model
from ..research_ai85 import study
from . import champteams_opponent, ezpe_opponent, external_matches, legal_values
from .terminal_gate_audit import digest


BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot


def evaluate(root, cards, rival, args, arm, spec, *, options):
    play, opponent = lab85.play, lab85.opponent
    model = None
    if arm == "legal-value":
        configure_torch()
        model = load_model(options.terminal_net, cards)

    def observed(experiment, catalog, seed, seat, enemy, foe, indexed, candidate):
        counts = Counter()
        with ExitStack() as patches:
            if model is not None:
                patches.enter_context(legal_values.attach(candidate.battle, model, counts))
            result = play(experiment, catalog, seed, seat, enemy, foe, indexed, candidate)
        result["finalist_value"] = dict(counts)
        if isinstance(foe, ezpe_opponent.EzpeCourse):
            result["external_policy"] = dict(foe.metrics)
        return result

    with ExitStack() as stack:
        if rival == external_matches.EZPE:
            translator, rebuild = champteams_opponent.load_observer(args.quicksilver, args.ace_trainer)
            runner = stack.enter_context(champteams_opponent.ArenaEngine(
                options.ezpe_runtime, args.quicksilver, bridge=ezpe_opponent.RUNTIME))

            def external(name, seed, profiles, pivot):
                if name == external_matches.EZPE:
                    return ezpe_opponent.EzpeCourse(runner, translator, rebuild, cards, profiles)
                return opponent(name, seed, profiles, pivot)

            stack.enter_context(patch.object(lab85, "opponent", external))
        stack.enter_context(patch.object(lab85, "play", observed))
        return BASE_EVALUATE(root, cards, rival, args, "frozen", spec)


def snapshot(args, cards, spec, *, options):
    paths = (Path(__file__), Path(legal_values.__file__), options.terminal_net / "state_dict.pt",
             options.terminal_net / "config.json")
    locked = BASE_SNAPSHOT(args, cards, spec) | {"finalist_value": {
        "source": {str(path): digest(path) for path in paths},
        "scale": legal_values.SCALE, "cap": legal_values.MAX_CORRECTION, "gate": legal_values.GATE,
        "minimum_inference_time": legal_values.MIN_INFERENCE_SECONDS}}
    if external_matches.EZPE in args.opponents:
        ezpe = argparse.Namespace(opponent=external_matches.EZPE, source=options.ezpe_source,
                                  runtime=options.ezpe_runtime, quicksilver=args.quicksilver)
        locked["external_source"] = external_matches.source_lock(ezpe)
    return locked


if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--terminal-net", type=Path, required=True)
    cli.add_argument("--ezpe-source", type=Path, required=True)
    cli.add_argument("--ezpe-runtime", type=Path, required=True)
    options, remaining = cli.parse_known_args()
    sys.argv[1:] = remaining
    with (
        patch.object(quicksilver80, "GENERALIZATION", (*quicksilver80.GENERALIZATION, external_matches.EZPE)),
        patch.object(study, "ARMS", {"frozen": (False, False, False), "legal-value": (False, False, False)}),
        patch.object(study, "evaluate_arm", partial(evaluate, options=options)),
        patch.object(study, "snapshot", partial(snapshot, options=options)),
    ):
        study.main()
