"""Test a recurrent search proposal model against the unchanged battle budget."""

import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import torch

from .. import lab85
from ..battle_league import configure_torch, load_model
from ..joint import JointPolicy
from ..research_ai85 import study
from ..research_learn80.distill_search import SearchExamples


BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot


class SearchScout:
    def __init__(self, profiles, model):
        self.encoder = SearchExamples(profiles)
        self.ranker = JointPolicy(profiles)
        self.model = model
        self.trace = []
        self.menu = []
        self.last = None
        self.seconds = 0.
        self.calls = 0
        self.final_matches = 0

    @torch.inference_mode()
    def infer(self, decision, history):
        self.ranker.history = history
        features, menu = self.encoder.encode_menu(decision, self.ranker)
        state, actions, cards, mons, legal = features
        padding = [(0.,) * (len(state) + len(actions[0]))] * (self.model.history_steps-len(self.trace))
        tensors = [torch.tensor([value], dtype=dtype) for value, dtype in zip(
            (state, actions, cards, mons, legal, [*padding, *self.trace]),
            (torch.float32, torch.float32, torch.long, torch.float32, torch.bool, torch.float32), strict=True)]
        logits, q, _ = self.model(*tensors)
        self.last = state, actions, menu
        return logits[0, :len(menu)], q[0, :len(menu)].sigmoid(), menu

    def proposals(self, decision, history, events, limit=5):
        now = perf_counter()
        logits, values, menu = self.infer(decision, history)
        policy = logits + .80 * values
        self.menu = [menu[i] for i in policy.topk(min(limit,len(menu))).indices.tolist()]
        self.seconds += perf_counter()-now
        self.calls += 1
        return self.menu

    def remember(self, selected):
        if self.last is not None:
            state, actions, menu = self.last
            if selected in menu:
                self.trace.append((*state, *actions[menu.index(selected)]))
                self.trace = self.trace[-self.model.history_steps:]
            else:
                self.trace.clear()
            self.final_matches += selected in self.menu
        self.last = None


def evaluate(root, cards, rival, args, arm, spec, *, checkpoint):
    if arm == "frozen":
        return BASE_EVALUATE(root, cards, rival, args, arm, spec)
    if arm != "scout":
        raise ValueError("Use frozen and scout for the fixed-budget Battle proposal comparison")
    configure_torch()
    model = load_model(checkpoint, cards)
    play = lab85.play

    def observed(experiment, catalog, seed, seat, rival, opponent, indexed, candidate):
        scout = SearchScout(candidate.battle.profiles, model)
        candidate.battle.scout = scout
        original = candidate.battle._plan

        def plan(*args, **kwargs):
            selected = original(*args, **kwargs)
            scout.remember(selected)
            return selected

        with patch.object(candidate.battle, "_plan", plan):
            game = play(experiment, catalog, seed, seat, rival, opponent, indexed, candidate)
        game["learned_scout"] = dict(calls=scout.calls, played_candidate=scout.final_matches, cpu_seconds=scout.seconds)
        return game

    with patch.object(lab85, "play", observed):
        return BASE_EVALUATE(root, cards, rival, args, "frozen", spec)


def snapshot(*params, checkpoint):
    paths = (Path(__file__), checkpoint/"state_dict.pt", checkpoint/"config.json")
    return BASE_SNAPSHOT(*params) | {"battle_ablation": "recurrent scout replaces baseline nominations; same search budget",
        "battle_files": {str(path): sha256(path.read_bytes()).hexdigest() for path in paths}}


if __name__ == "__main__":
    local = argparse.ArgumentParser(add_help=False)
    local.add_argument("--scout-net", type=Path, required=True)
    settings, remaining = local.parse_known_args()
    sys.argv[1:] = remaining
    with patch.object(study, "ARMS", {"frozen": (False, False, False), "scout": (False, False, False)}), \
            patch.object(study, "evaluate_arm", partial(evaluate, checkpoint=settings.scout_net)), \
            patch.object(study, "snapshot", partial(snapshot, checkpoint=settings.scout_net)):
        study.main()
