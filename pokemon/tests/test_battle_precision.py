import numpy as np
import pytest

from pokemon_agent.research_policy.battle_precision_audit import coefficient, score, unpack
from pokemon_agent.research_policy.battle_precision_data import FULL, PILOT_FULL, SHORT, screen


def test_screen_keeps_only_search_supported_joint_moves():
    search = np.array([[0., -.22, -.07, -.03, -.41], [0., -.02, -.05, -.03, .10]])
    assert screen(search) == [0, 3, 2]


def test_control_variate_uses_matched_material_and_independent_scoring_draws():
    weights = np.array([1.])
    pilot_material = np.linspace(-.1, .1, PILOT_FULL).reshape(1, PILOT_FULL, 1)
    pilot_terminal = 2 * pilot_material + .05
    pilot = [("p", "train", (weights, pilot_terminal, pilot_material, np.zeros((1, PILOT_FULL))))]
    assert coefficient(pilot)["alpha"] == pytest.approx(2.)

    material = np.zeros((1, FULL + SHORT, 1))
    material[:, :4] = .05
    material[:, FULL:] = -.025
    terminal = np.zeros((1, FULL, 1))
    terminal[:, :4] = .10
    terminal[:, 8:] = .06
    costs = np.ones((1, FULL + SHORT))
    result = score((weights, terminal, material, costs), 2.)
    assert result["terminal4"]["changes"] == 1
    assert result["terminal4"]["decision_gain"] == pytest.approx(.06)
    assert result["terminal4_short8"]["changes"] == 0
    assert result["terminal4_short8"]["ms"] == 12.
    terminal[:, 8:] = -.50
    repeated = score((weights, terminal, material, costs), 2.)
    assert repeated["terminal4_short8"]["changes"] == 0
    assert repeated["terminal4"]["decision_gain"] == pytest.approx(-.50)


def test_unpacked_trial_cannot_repeat_a_seed_from_selection():
    seeds = [[0, 0, 0, n] for n in range(FULL + SHORT)]
    row = {"seat": "p1", "turn": 2, "indices": [0, 1], "weights": [1.], "groups": [{}],
           "terminal": np.zeros((1, FULL, 2)), "material": np.zeros((1, FULL + SHORT, 2)),
           "elapsed_ms": np.ones((1, FULL + SHORT)), "seeds": seeds}
    assert unpack(row, "held", "p1")[1].shape == (1, FULL, 1)
    seeds[-1] = seeds[0]
    with pytest.raises(ValueError, match="repeated seed"):
        unpack(row, "held", "p1")
