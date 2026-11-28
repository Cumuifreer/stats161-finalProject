"""Isolate the learned Preview shortlist in equal-clock complete matches."""

import argparse
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from .. import lab85, quicksilver80
from ..battle_league import configure_torch
from ..draft_league import read
from ..research_ai85 import study
from ..research_learn80.preview_outcome import PreviewOutcome
from ..sim import fingerprint
from .abra_opponent import ABRA, AbraCourse, AbraEngine, fingerprints
from .champteams_opponent import ArenaEngine, load_observer
from .ezpe_opponent import CALIBRATION as EZPE, RUNTIME as EZPE_BRIDGE, EzpeCourse
from .external_matches import source_lock


ARMS = dict.fromkeys(("frozen", "preview-shortlist"), (False, False, False))
BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot


def evaluate(root, cards, rival, args, arm, spec, *, models):
    previous_play, previous_opponent = lab85.play, lab85.opponent
    learned = None
    if arm == "preview-shortlist":
        configure_torch()
        config = read(models.preview_net / "config.json")
        if config["catalog"] != fingerprint(cards):
            raise ValueError("Preview ranker uses a different card catalog")
        learned = PreviewOutcome(**config["network"]).eval()
        learned.load_state_dict(torch.load(models.preview_net / "state_dict.pt", map_location="cpu", weights_only=True))

    def play(experiment, catalog, seed, seat, enemy, foe, indexed, candidate):
        with ExitStack() as stack:
            if learned is not None:
                space, _ = candidate.preview.learner
                # The existing shortlist width, Showdown search clock, late
                # Draft network and opening opponent forecast all stay intact.
                stack.enter_context(patch.object(candidate.preview, "learner", (space, learned)))
            result = previous_play(experiment, catalog, seed, seat, enemy, foe, indexed, candidate)
        if isinstance(foe, (AbraCourse, EzpeCourse)):
            result["external_policy"] = dict(foe.metrics)
        return result

    with ExitStack() as stack:
        if rival == ABRA:
            engine = stack.enter_context(AbraEngine(models.abra_source))

            def external(profiles):
                return AbraCourse(engine, models.parser_source, models.parser_runtime, cards, profiles)
        elif rival == EZPE:
            translator, rebuild = load_observer(args.quicksilver, args.ace_trainer)
            arena = stack.enter_context(ArenaEngine(models.ezpe_runtime, args.quicksilver, bridge=EZPE_BRIDGE))

            def external(profiles):
                return EzpeCourse(arena, translator, rebuild, cards, profiles)

        if rival in (ABRA, EZPE):
            def opponent(name, seed, profiles, pivot):
                if name == rival:
                    return external(profiles)
                return previous_opponent(name, seed, profiles, pivot)

            stack.enter_context(patch.object(lab85, "opponent", opponent))
        stack.enter_context(patch.object(lab85, "play", play))
        return BASE_EVALUATE(root, cards, rival, args, "frozen", spec)


def snapshot(args, cards, spec, *, models):
    paths = (Path(__file__), models.preview_net / "state_dict.pt", models.preview_net / "config.json")
    result = BASE_SNAPSHOT(args, cards, spec) | {
        "preview_shortlist": {str(path): sha256(path.read_bytes()).hexdigest() for path in paths},
        "changed_component": "Preview85.learner only",
    }
    if ABRA in args.opponents:
        if any(path is None for path in (models.abra_source, models.parser_source, models.parser_runtime)):
            raise ValueError("The ABRA opponent needs reviewed source and parser fixtures")
        result["abra"] = fingerprints(models.abra_source, models.parser_source, models.parser_runtime)
    if EZPE in args.opponents:
        if models.ezpe_source is None or models.ezpe_runtime is None:
            raise ValueError("The EZPE opponent needs reviewed source and scorer runtime fixtures")
        result["ezpe"] = source_lock(argparse.Namespace(opponent=EZPE, source=models.ezpe_source,
                                                         runtime=models.ezpe_runtime, quicksilver=args.quicksilver))
    return result


if __name__ == "__main__":
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--preview-net", type=Path, required=True)
    for name in ("abra-source", "parser-source", "parser-runtime", "ezpe-source", "ezpe-runtime"):
        options.add_argument(f"--{name}", type=Path)
    models, remaining = options.parse_known_args()
    sys.argv[1:] = remaining
    with (
        patch.object(quicksilver80, "GENERALIZATION", (*quicksilver80.GENERALIZATION, ABRA, EZPE)),
        patch.object(study, "ARMS", ARMS),
        patch.object(study, "evaluate_arm", partial(evaluate, models=models)),
        patch.object(study, "snapshot", partial(snapshot, models=models)),
    ):
        study.main()
