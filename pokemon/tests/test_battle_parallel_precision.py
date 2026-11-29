from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from pokemon_agent.research_policy.battle_finalists import attach
from pokemon_agent.research_policy.battle_parallel_precision import ParallelPrecision, independent_trials, stable_choice


def test_parallel_precision_restores_order_before_comparing_halves():
    def send(*, trials, **kwargs):
        return {"pairs": len(trials), "outcomes": [trial["value"] for trial in trials], "elapsed": [1.] * len(trials)}

    pool = ParallelPrecision([], lanes=4)
    pool.disabled = False
    pool.workers = [SimpleNamespace(call=lambda command, **kwargs: send(**kwargs)) for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool.executor:
        trials = [{"value": i} for i in range(21)]
        result = pool.run([], [], trials, perf_counter() + 1.)
    assert result == {"pairs": 21, "outcomes": list(range(21)), "elapsed": [1.] * 21}


def test_parallel_precision_discards_incomplete_batch_at_deadline():
    release = Event()
    begin = Event()

    def call(*_, **unused):
        begin.set()
        release.wait(1.)
        return {"pairs": 1, "outcomes": [1], "elapsed": [1.]}

    pool = ParallelPrecision([], lanes=1)
    pool.disabled = False
    pool.workers = [SimpleNamespace(call=call, process=SimpleNamespace(kill=release.set))]
    with ThreadPoolExecutor(max_workers=1) as pool.executor:
        result = pool.run([], [], [{}], perf_counter() + .15)
    assert begin.is_set() and release.is_set() and pool.disabled
    assert result == {"reason": "wall_budget", "pairs": 0}


def test_only_consistent_positive_terminal_difference_can_replace_frozen():
    draws = np.zeros((1, 8, 3, 2))
    draws[0, :, 1, 0] = 1.
    draws[0, :4, 2, 0] = 1.
    weights = np.array([1.])
    assert stable_choice(draws.reshape(-1, 3, 2).tolist(), weights, 2) == 1
    draws[0, 4:, 1, 0] = 0.
    assert stable_choice(draws.reshape(-1, 3, 2).tolist(), weights, 2) == 0


def test_public_trial_draws_differ_across_scenarios_and_repeat_from_same_view():
    setups = [{"seat": "p1", "events": ["turn"], "lineups": ["hypothesis"]}]
    groups = [{"world": 0, "reply": 2, "style": j} for j in (0, 3)]
    trials = independent_trials(setups, groups)
    assert trials == independent_trials(setups, groups)
    assert len(set(tuple(draw["seed"]) for draw in trials)) == 16
    assert [draw["hp"] for draw in trials] == [.25, .75] * 8


def test_additive_early_probe_preserves_frozen_plan_clocks():
    clocks = []

    def plan(decision, seat, evidence, ranked, coarse):
        clocks.append((battle.move_budget, decision.seconds_left, decision.bank_seconds_left))
        return "base"

    worker = SimpleNamespace(call=lambda *a, **k: None)
    battle = SimpleNamespace(_plan=plan, _score=lambda *a: None, worker=worker, move_budget=3.6)
    counts = Counter()
    with attach(battle, None, None, None, terminal=lambda *args: None, counts=counts,
                terminal_extra=1.45, terminal_turns=(1, 2)):
        for turn in (1, 3):
            decision = SimpleNamespace(observation={"turn": turn}, seconds_left=50., bank_seconds_left=112.)
            assert battle._plan(decision, "p1", None, None, None) == "base"
    assert clocks == [(3.6, 50., 112.)] * 2
    assert counts == {"missing_finals": 1}


def test_additive_probe_cannot_spend_the_last_second_of_battle_bank():
    def plan(decision, seat, evidence, ranked, coarse):
        battle._score((0, [], []), seat, ["base", "alternative"], [], float("inf"), 2)
        return "base"

    def terminal(*args):
        raise AssertionError("The early confirmation must respect the remaining bank")

    worker = SimpleNamespace(call=lambda *a, **k: None)
    battle = SimpleNamespace(_plan=plan, _score=lambda *a: [0., .1], worker=worker, move_budget=3.6)
    counts = Counter()
    decision = SimpleNamespace(observation={"turn": 1}, seconds_left=50., bank_seconds_left=.5)
    with attach(battle, None, None, None, terminal=terminal, counts=counts,
                terminal_extra=1.45, terminal_turns=(1, 2)):
        assert battle._plan(decision, "p1", None, None, None) == "base"
    assert counts == {"budget": 1}
