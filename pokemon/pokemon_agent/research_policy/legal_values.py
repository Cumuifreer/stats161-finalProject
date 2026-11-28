"""Score the exact legal finalists with the frozen action feature schema."""

from dataclasses import replace
from math import tanh
from time import perf_counter
from unittest.mock import patch

import torch

from ..joint import JointPolicy
from ..public_planning import _diverse, _ordered
from ..research_learn80.distill_search import WIDTH, SearchExamples
from ..search import _key
from ..tactics import SLOTS, tactical_actions
from .population_fit import GATE


SCALE = .55
MAX_CORRECTION = .12
MIN_INFERENCE_SECONDS = .06


class LegalActionValues:
    def __init__(self, profiles, model):
        self.ranker = JointPolicy(profiles)
        self.encoder = SearchExamples(profiles)
        self.model = model
        self.trace = []

    def prepare(self, decision, history):
        self.ranker.history = history
        coarse = tactical_actions(decision)
        ranked = self.ranker.rank(decision)
        prefix = _diverse(_ordered((action for action, _ in ranked), coarse), min(WIDTH, len(decision.actions)))
        entities = self.encoder(decision, history, ranked)
        self.state, self.cards, self.mons = entities[0], entities[2], entities[3]
        features = self.encoder.base.encode(decision, history=history)
        self.features = {_key(decision.actions[i]): row for i, row in
                         zip(features.action_indices, features.actions, strict=True)}
        self.prefix = {_key(action): i for i, action in enumerate(prefix)}
        self.local = {_key(action): details.get("score", 0.) for action, details in ranked}
        self.first, self.floor = self.local[_key(ranked[0][0])], self.local[_key(ranked[-1][0])]
        self.menu = prefix
        self.cache = {}

    def row(self, action):
        key = _key(action)
        score = self.local.get(key, self.floor)
        switches = [self.encoder.card_ids.get(action[slot].get("species"), 0) / len(self.encoder.card_ids)
                    for slot in SLOTS]
        # The capped rank retains the learned feature range for legal rows
        # outside the training shortlist. It does not alter any prefix row.
        position = self.prefix.get(key, WIDTH - 1) / (WIDTH - 1)
        return (*self.features[key], score, score - self.first, position, *switches)

    @torch.inference_mode()
    def values(self, actions):
        keys = [_key(action) for action in actions]
        fresh = {key: action for key, action in zip(keys, actions, strict=True) if key not in self.cache}
        if fresh:
            rows = [self.row(action) for action in fresh.values()]
            padding = [(0.,) * (len(self.state) + len(rows[0]))] * (self.model.history_steps - len(self.trace))
            fields = (self.state, rows, self.cards, self.mons, [True] * len(rows), [*padding, *self.trace])
            types = (torch.float32, torch.float32, torch.long, torch.float32, torch.bool, torch.float32)
            inputs = [torch.tensor([value], dtype=dtype) for value, dtype in zip(fields, types, strict=True)]
            _, q, _ = self.model(*inputs)
            self.cache.update(zip(fresh, q[0].tolist(), strict=True))
        return [self.cache[key] for key in keys]

    def remember(self, chosen):
        if self.model.history_steps:
            self.trace.append((*self.state, *self.row(chosen)))
            self.trace = self.trace[-self.model.history_steps:]


def attach(battle, model, counts):
    model_values = LegalActionValues(battle.profiles, model)
    original_plan, original_score = battle._plan, battle._score

    def score(world, seat, actions, seeds, deadline, depth):
        scores = original_score(world, seat, actions, seeds, deadline, depth)
        if depth != 2 or scores is None:
            return scores
        covered = any(_key(action) not in model_values.prefix for action in actions)
        counts["finalist_lists"] += 1
        counts["outside_old_prefix"] += covered
        started = perf_counter()
        if started + MIN_INFERENCE_SECONDS >= deadline:
            counts["skipped_clock"] += 1
            return scores
        values = model_values.values(actions)
        counts["evaluation_us"] += round((perf_counter() - started) * 1e6)
        counts["evaluated_finalist_lists"] += 1
        counts["evaluated_outside_prefix"] += covered
        if perf_counter() >= deadline or tanh((max(values) - min(values)) / 2) < GATE:
            counts["skipped_gate_or_clock"] += 1
            return scores
        relative = [tanh((value - values[0]) / 2) for value in values]
        adjusted = [score + max(-MAX_CORRECTION, min(MAX_CORRECTION, SCALE * effect))
                    for score, effect in zip(scores, relative, strict=True)]
        counts["adjusted_finalist_lists"] += 1
        counts["changed_leader"] += max(range(len(scores)), key=scores.__getitem__) != max(
            range(len(adjusted)), key=adjusted.__getitem__)
        return adjusted

    def plan(decision, seat, evidence, ranked, coarse):
        started = perf_counter()
        model_values.prepare(decision, battle.joint.history)
        elapsed = perf_counter() - started
        counts["encoding_us"] += round(elapsed * 1e6)
        counts["decisions"] += 1
        budget = battle.move_budget
        battle.move_budget = budget - elapsed
        if decision.seconds_left is not None:
            decision = replace(decision, seconds_left=max(1e-6, decision.seconds_left - elapsed))
        try:
            chosen = original_plan(decision, seat, evidence, ranked, coarse)
        finally:
            battle.move_budget = budget
        model_values.remember(chosen)
        return chosen

    return patch.multiple(battle, _plan=plan, _score=score)
