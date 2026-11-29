"""Compare a learned terminal-value prior at the existing search budget."""

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from .. import lab85
from ..battle_league import configure_torch, load_model
from ..research_ai85 import study
from ..search import _key
from . import scout_matches


BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot
SCALE = .95
CAP = .18
MIN_SPREAD = .08


def attach(battle, model, counts):
    oracle = scout_matches.SearchScout(battle.profiles, model)
    original_plan, original_score = battle._plan, battle._score
    learned = {}

    def score(world, seat, actions, seeds, deadline, depth):
        scores = original_score(world, seat, actions, seeds, deadline, depth)
        if depth != 2 or scores is None:
            return scores
        values = [learned.get(_key(action)) for action in actions]
        if any(value is None for value in values):
            counts["incomplete_menu"] += 1
            return scores
        if max(values) - min(values) < MIN_SPREAD:
            counts["low_spread"] += 1
            return scores
        counts["depth2_adjustments"] += 1
        revised = [score + max(-CAP, min(CAP, SCALE * (value - values[0])))
                   for value, score in zip(values, scores, strict=True)]
        counts["depth2_orders_changed"] += max(range(len(scores)), key=scores.__getitem__) != max(
            range(len(revised)), key=revised.__getitem__)
        return revised

    def plan(decision, seat, evidence, ranked, coarse):
        nonlocal learned
        began = perf_counter()
        _, q, menu = oracle.infer(decision, battle.joint.history)
        learned = {_key(action): value for action, value in zip(menu, q.tolist(), strict=True)}
        elapsed = perf_counter() - began
        counts["evaluations"] += 1
        counts["inference_us"] += round(elapsed * 1e6)
        budget = battle.move_budget
        battle.move_budget = budget - elapsed
        try:
            selected = original_plan(decision, seat, evidence, ranked, coarse)
        finally:
            battle.move_budget = budget
        oracle.remember(selected)
        return selected

    return patch.multiple(battle, _plan=plan, _score=score)


def evaluate(root, cards, rival, args, arm, spec, *, checkpoint):
    if arm == "frozen":
        return BASE_EVALUATE(root, cards, rival, args, arm, spec)
    configure_torch()
    model = load_model(checkpoint, cards)
    play = lab85.play

    def observed(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate):
        counts = Counter()
        with attach(candidate.battle, model, counts):
            game = play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate)
        game["terminal_prior"] = dict(counts)
        return game

    with patch.object(lab85, "play", observed):
        return BASE_EVALUATE(root, cards, rival, args, "frozen", spec)


def snapshot(*params, checkpoint):
    files = (Path(__file__), Path(scout_matches.__file__), checkpoint / "state_dict.pt", checkpoint / "config.json")
    return BASE_SNAPSHOT(*params) | {"terminal_prior": {"scale": SCALE, "cap": CAP, "spread": MIN_SPREAD,
         "scope": "completed depth-two rows only, inference charged to the unchanged search budget",
         "source": {str(path): sha256(path.read_bytes()).hexdigest() for path in files}}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--terminal-net", type=Path, required=True)
    options, unused = cli.parse_known_args()
    sys.argv[1:] = unused
    with (
        patch.object(study, "ARMS", {"frozen": (False, False, False), "terminal": (False, False, False)}),
        patch.object(study, "evaluate_arm", partial(evaluate, checkpoint=options.terminal_net)),
        patch.object(study, "snapshot", partial(snapshot, checkpoint=options.terminal_net)),
    ):
        study.main()
