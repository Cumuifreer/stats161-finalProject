"""Require an independent terminal sample before replacing a frozen finalist."""

from random import Random
from time import perf_counter

import numpy as np

from ..sim import fingerprint
from .live_finalist_prior import (IPC_SECONDS, MEAN_SCORE_FLOOR, TERMINAL_FLOOR,
                                  WORST_SCORE_FLOOR, PriorTerminal)


CONFIRMATION_RESERVE_SECONDS = .35


def trials(worlds):
    """Keep v55's distribution and seeds, assigning draw zero and one to separate passes."""
    first, second = [], []
    for number, world in enumerate(worlds):
        setup = world["setup"]
        rng = Random(fingerprint(["all-worlds-prior-qualifier-v1", setup["seat"],
                                  setup["events"], setup["lineups"], number]))
        for style in (0, 3):
            for index, batch in enumerate((first, second)):
                seed = [rng.randrange(65536) for _ in range(4)]
                reply = rng.choices(world["replies"], world["mass"], k=1)[0]
                batch.append({"world": number, "style": style, "seed": seed,
                              "reply": reply, "hp": .75 if index else .25})
    return first, second


def eligible(frame):
    scores = np.asarray(frame["scores"], dtype=float)
    return [action for action, mean, worst in zip(frame["options"], scores.mean(0), scores.min(0), strict=True)
            if mean >= -MEAN_SCORE_FLOOR and worst >= -WORST_SCORE_FLOOR]


def terminal_gaps(outcomes, draws, options):
    value = np.asarray(outcomes, dtype=float)
    if value.shape != (draws, options, 2) or not np.isin(value[:, :, 0], (0., .5, 1.)).all():
        raise ValueError("A complete terminal batch needs a legal result for every action and draw")
    return value[:, 1:, 0] - value[:, :1, 0]


def nomination(gaps):
    means = gaps.mean(0)
    alternative = int(means.argmax())
    return alternative + 1 if means[alternative] >= TERMINAL_FLOOR else 0


def confirmed(first, second):
    return bool(second.mean() > 0. and (first.mean() + second.mean()) / 2 >= TERMINAL_FLOOR)


class StableTerminal(PriorTerminal):
    def review(self, frame, deadline, counts):
        options = eligible(frame)
        if len(options) < 2:
            counts["terminal_clear_search_preference"] += 1
            return None
        began = perf_counter()
        if began + IPC_SECONDS + CONFIRMATION_RESERVE_SECONDS + .20 >= deadline:
            counts["terminal_no_time"] += 1
            return None
        setups = [world["setup"] for world in frame["worlds"]]
        first, second = trials(frame["worlds"])
        counts["terminal_attempts"] += 1
        try:
            original = self.pass_(setups, options, first, deadline - IPC_SECONDS - CONFIRMATION_RESERVE_SECONDS,
                                  counts, "selection")
            if original is None:
                return None
            choice = nomination(original)
            if not choice:
                counts["terminal_complete"] += 1
                return None
            counts["terminal_nominations"] += 1
            final = self.pass_(setups, [options[0], options[choice]], second, deadline - IPC_SECONDS,
                               counts, "confirmation")
            if final is None:
                return None
            if perf_counter() >= deadline:
                counts["terminal_late"] += 1
                return None
            counts["terminal_complete"] += 1
            if not confirmed(original[:, choice - 1], final[:, 0]):
                counts["terminal_disagreed"] += 1
                return None
            self.used = True
            counts["terminal_supported"] += 1
            counts[f"terminal_proposed_on_turn_{frame['turn']}"] += 1
            if self.act:
                counts["changed"] += 1
                return options[choice]
            return None
        finally:
            elapsed = round((perf_counter() - began) * 1e6)
            counts["terminal_review_us"] += elapsed
            counts["terminal_max_review_us"] = max(elapsed, counts["terminal_max_review_us"])

    def pass_(self, setups, options, draws, deadline, counts, name):
        paths = len(options) * len(draws)
        counts["terminal_requested_paths"] += paths
        result = self.pool.run(setups, options, draws, deadline)
        if reason := result.get("reason"):
            counts[f"terminal_{name}_{reason}"] += 1
            return None
        counts["terminal_completed_paths"] += paths
        return terminal_gaps(result["outcomes"], len(draws), len(options))
