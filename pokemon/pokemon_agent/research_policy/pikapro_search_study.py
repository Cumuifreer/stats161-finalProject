"""Give an action-aware model one proposal slot in the frozen Showdown search."""

import argparse
from contextlib import ExitStack
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .. import lab85
from ..game import PREVIEW, ident
from ..research_ai85 import study
from . import pikapro_matches, pikapro_selfplay


BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot


@lru_cache(maxsize=1)
def load_runtime(checkpoint, source, runtime, catalog_path):
    from ..draft_league import read

    torch.set_num_threads(1)
    return pikapro_matches.load(SimpleNamespace(source=source, runtime=runtime, device="cpu"),
                                [checkpoint], read(catalog_path))


def install(stack, candidate, course):
    original_choice = candidate.choose_with_public_history
    originals = candidate.battle._proposals
    plan = candidate.battle._plan
    latest = None

    def choose(decision, seat, evidence):
        if decision.phase == PREVIEW:
            # The unchanged champion chooses its four. The proposer receives only
            # the actual player's own request and the public Showdown protocol.
            course.local.observe(decision)
            course.channel.receive(decision, seat, evidence)
            return candidate(decision)
        return original_choice(decision, seat, evidence)

    def propose(decision, seat, rosters, evidence):
        nonlocal latest
        baseline = originals(decision, seat, rosters, evidence)
        left = min(decision.seconds_left or 0, decision.bank_seconds_left or 0)
        if not baseline or len(decision.actions) < 18 or left < 12.:
            return baseline
        start = perf_counter()
        previous = course.metrics["moving_projected"]
        option = course.choose_with_public_history(decision, seat, evidence)
        candidate.battle.counts["typed_proposal_ms"] += round(1000 * (perf_counter() - start), 3)
        if course.metrics["moving_projected"] == previous or option in baseline:
            return baseline
        latest = option
        candidate.battle.counts["typed_proposal_inserted"] += 1
        return [*baseline[:-1], option]

    def observed(*args, **kwargs):
        nonlocal latest
        latest = None
        selected = plan(*args, **kwargs)
        if latest is not None and selected == latest:
            candidate.battle.counts["typed_proposal_played"] += 1
        return selected

    stack.enter_context(patch.object(candidate, "needs_preview_request", True, create=True))
    stack.enter_context(patch.object(candidate, "choose_with_public_history", choose))
    stack.enter_context(patch.object(candidate.battle, "_proposals", propose))
    stack.enter_context(patch.object(candidate.battle, "_plan", observed))


def evaluate(root, cards, rival, args, arm, spec, *, native):
    if arm == "frozen":
        return BASE_EVALUATE(root, cards, rival, args, arm, spec)
    if arm != "typed-proposal":
        raise ValueError("Expected the frozen or typed-proposal arm")
    rl, [(model, allowed, mode, typing)] = load_runtime(native.checkpoint, native.source, native.runtime, lab85.CATALOG)
    if mode != "legacy" or typing != "visible":
        raise ValueError("This comparison uses the action-aware model with no public roster append")
    indexed = {ident(card["species"]): card for card in cards}
    original = lab85.play

    def play(experiment, catalog, root, seat, rival, opponent, index, candidate):
        course = pikapro_matches.LearnedCourse(rl, model, allowed, indexed, candidate.battle.profiles, "cpu", mode, typing)
        with ExitStack() as stack:
            install(stack, candidate, course)
            game = original(experiment, catalog, root, seat, rival, opponent, index, candidate)
        game["typed_proposer"] = dict(course.metrics)
        return game

    with patch.object(lab85, "play", play):
        return BASE_EVALUATE(root, cards, rival, args, "frozen", spec)


def snapshot(*args, native):
    files = (Path(__file__), native.checkpoint, native.checkpoint.parent / "config.json", Path(pikapro_matches.__file__),
             Path(pikapro_selfplay.__file__), native.source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl")
    return BASE_SNAPSHOT(*args) | {"native_checkpoint_files": {str(path): sha256(path.read_bytes()).hexdigest() for path in files},
                                  "proposer": "one replacement at unchanged candidate width and search clock"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    for name in ("checkpoint", "source", "runtime"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    native, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    with (patch.object(study, "ARMS", dict.fromkeys(("frozen", "typed-proposal"), (False, False, False))),
          patch.object(study, "evaluate_arm", partial(evaluate, native=native)),
          patch.object(study, "snapshot", partial(snapshot, native=native))):
        study.main()
