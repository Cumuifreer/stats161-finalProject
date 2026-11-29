"""Verify simultaneous reply security and the cap on nominal loss."""

from collections import Counter
from types import SimpleNamespace

import numpy as np

from pokemon_agent.research_policy.belief_matrix import MAX_EXPECTED_LOSS, attach, solve, values


def test_matching_pennies_uses_a_balanced_policy():
    world = (1., np.array([[1., -1.], [-1., 1.]]), np.array([.5, .5]))
    policy, change = solve([world], 0)
    np.testing.assert_allclose(policy, [.5, .5], atol=.02)
    assert change["security"] > .95


def test_protective_policy_respects_the_expected_loss_cap():
    world = (1., np.array([[1., -.6], [.7, .7]]), np.array([.95, .05]))
    policy, change = solve([world], 0)
    expected, security = values(policy, [world])
    base, base_security = values(np.array([1., 0.]), [world])
    assert change is not None and security > base_security
    assert base - expected <= MAX_EXPECTED_LOSS + 1e-8


def test_dominant_anchor_is_preserved():
    world = (1., np.array([[1., 1.], [-1., -.2]]), np.array([.5, .5]))
    policy, change = solve([world], 0)
    assert list(policy) == [1., 0.]
    assert change is None


def test_planner_reuses_completed_matrix_without_an_extra_simulator_call():
    left = {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": "protect"},
            "slot_1": {"type": "pass"}}
    right = {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": "tackle", "target": 1},
             "slot_1": {"type": "pass"}}
    actions = [left, right]
    calls = []

    def worker(command, **payload):
        calls.append((command, payload))
        return {"matrix": [[[1.], [-1.]], [[-1.], [1.]]]}

    battle = SimpleNamespace(worker=SimpleNamespace(call=worker), pending={}, move_budget=4., counts=Counter())
    battle._world = lambda *args: ((0, actions, [.5, .5]), {})
    battle._score = lambda world, seat, choices, seeds, deadline, depth: (
        battle.worker.call("evaluate", replies=world[1]) and [0., 0.])

    def plan(decision, *_):
        world, distributions = battle._world(decision, "p1", "p2", {}, {}, "team", 0, set(), 1.)
        battle.pending["team"] = 1., distributions
        battle._score(world, "p1", actions, [[1, 2, 3, 4]], 1., 2)
        return left

    battle._plan = plan
    rng = SimpleNamespace(choices=lambda options, weights: [options[int(weights[1] > .4)]])
    with attach(battle, rng):
        assert battle._plan(SimpleNamespace(seconds_left=5.)) == right
    assert len(calls) == 1
    assert battle.counts["belief_matrix_changes"] == 1
