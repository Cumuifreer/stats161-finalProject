"""Allocate four early screening replies across plausible public lineups."""

from contextlib import contextmanager
from unittest.mock import patch


MIN_SECOND_MASS = .20


@contextmanager
def attach(battle):
    original = battle._wide_screen

    def screen(worlds, seat, options, seeds, deadline, turn):
        if turn > 2 or len(worlds) < 2:
            return original(worlds, seat, options, seeds, deadline, turn)
        a, b = worlds[:2]
        total = a[1] + b[1]
        if b[1] < MIN_SECOND_MASS * total or any(len(world[1]) < 2 for world, _ in (a, b)):
            return original(worlds, seat, options, seeds, deadline, turn)

        battle.counts["opening_two_world_screens"] += 1
        evaluated = []
        for (world_id, replies, weights), prior in (a, b):
            mass = sum(weights[:2])
            world = (world_id, replies[:2], [weight / mass for weight in weights[:2]])
            scores = battle._score(world, seat, options, seeds, deadline, 1)
            if scores is not None:
                evaluated.append((prior, scores))
        if not evaluated:
            return None
        if len(evaluated) == 1:
            battle.counts["opening_two_world_partial"] += 1
            return evaluated[0][1]
        battle.counts["opening_two_world_complete"] += 1
        (mass_a, scores_a), (mass_b, scores_b) = evaluated
        return [(mass_a * left + mass_b * right) / total for left, right in zip(scores_a, scores_b, strict=True)]

    with patch.object(battle, "_wide_screen", screen):
        yield
