"""Run one bounded terminal review from the frozen search's public finalists."""

from collections import Counter
from contextlib import contextmanager
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .battle_parallel_precision import ParallelPrecision
from .live_finalist_capture import record_search
from .live_finalist_public_redraw import propose


MAX_TURN = 5
EXTRA_SECONDS = 1.45
LANES = 2
IPC_SECONDS = .06
MEAN_SCORE_FLOOR = .20
WORST_SCORE_FLOOR = .40
TERMINAL_FLOOR = .10


class PriorPool(ParallelPrecision):
    def __init__(self, cards):
        super().__init__(cards, lanes=LANES)

    @staticmethod
    def send(worker, setups, options, trials, deadline):
        ms = (deadline - perf_counter()) * 1000
        if ms <= 0:
            return {"reason": "budget", "pairs": 0}
        return worker.call("action-effect", setups=setups, options=options, trials=trials, budget_ms=ms)


class BoundedRollouts:
    def __init__(self, pool, deadline):
        self.pool = pool
        self.deadline = deadline

    def call(self, command, *, setups, trials, options, budget_ms):
        if command != "action-effect":
            raise ValueError("Unexpected terminal review command")
        return self.pool.run(setups, options, trials, self.deadline)


class PriorTerminal:
    def __init__(self, pool, *, act):
        self.pool = pool
        self.act = act
        self.used = False

    def review(self, frame, deadline, counts):
        scores = np.asarray(frame["scores"], dtype=float)
        options = [action for action, mean, worst in zip(frame["options"], scores.mean(0), scores.min(0), strict=True)
                   if mean >= -MEAN_SCORE_FLOOR and worst >= -WORST_SCORE_FLOOR]
        if len(options) < 2:
            counts["terminal_clear_search_preference"] += 1
            return None
        now = perf_counter()
        if now + IPC_SECONDS + .20 >= deadline:
            counts["terminal_no_time"] += 1
            return None
        counts["terminal_attempts"] += 1
        counts["terminal_requested_paths"] += 4 * len(frame["worlds"]) * len(options)
        runner = BoundedRollouts(self.pool, deadline - IPC_SECONDS)
        index, paths, reason = propose(runner, frame["worlds"], options, TERMINAL_FLOOR)
        elapsed = round((perf_counter() - now) * 1e6)
        counts["terminal_review_us"] += elapsed
        counts["terminal_max_review_us"] = max(elapsed, counts["terminal_max_review_us"])
        if reason:
            counts["terminal_" + reason] += 1
            return None
        if perf_counter() >= deadline:
            counts["terminal_late"] += 1
            return None
        counts["terminal_complete"] += 1
        counts["terminal_completed_paths"] += paths
        if not index:
            return None
        self.used = True
        counts["terminal_supported"] += 1
        counts[f"terminal_proposed_on_turn_{frame['turn']}"] += 1
        if self.act:
            counts["changed"] += 1
            return options[index]
        return None


@contextmanager
def attach(battle, *unused, terminal, counts=None, terminal_extra=EXTRA_SECONDS, terminal_turns=None):
    """Observe the actual confirmation path and run only on ordinary move requests."""
    if not isinstance(terminal, PriorTerminal) or terminal_extra != EXTRA_SECONDS:
        raise ValueError("Use the registered public terminal review")
    metrics = counts if counts is not None else Counter()
    frames = {}
    original = battle._plan
    with record_search(battle, SimpleNamespace(round=0), frames):
        captured_plan = battle._plan

        def plan(decision, seat, evidence, ranked, coarse):
            turn = decision.observation["turn"]
            if terminal.used or turn > MAX_TURN or evidence["force_switch"]:
                return original(decision, seat, evidence, ranked, coarse)
            frames.clear()
            started = perf_counter()
            clocks = [clock for clock in (decision.seconds_left, decision.bank_seconds_left, 50.) if clock is not None]
            main_budget = battle.move_budget
            chosen = captured_plan(decision, seat, evidence, ranked, coarse)
            frame = frames.get(0)
            if frame is None:
                metrics["terminal_missing_finals"] += 1
                return chosen
            deadline = min(started + min(main_budget + terminal_extra, min(clocks) - 1.),
                           perf_counter() + terminal_extra)
            alternative = terminal.review(frame, deadline, metrics)
            return chosen if alternative is None else decision.validate(alternative)

        with patch.object(battle, "_plan", plan):
            yield
