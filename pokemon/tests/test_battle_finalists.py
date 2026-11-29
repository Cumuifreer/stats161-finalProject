import numpy as np

from pokemon_agent.research_policy.battle_finalists import finalize


def test_finalist_rows_keep_the_frozen_decision_at_index_zero():
    moves = ["pressure", "protect", "switch"]
    actions, margins = finalize("protect", [(0, moves, [.7, 1., .3]), (1, moves, [.4, .8, .9])])
    assert actions == ["protect", "pressure", "switch"]
    assert np.allclose(margins, [[0., -.3, -.7], [0., -.4, .1]])


def test_finalist_rows_require_a_common_valid_menu():
    assert finalize("protect", [(0, ["pressure", "switch"], [.4, .1])]) is None
    assert finalize("protect", [(0, ["protect", "switch"], [.4, float("nan")])]) is None
    assert finalize("protect", [(0, ["protect", "switch"], [.4, .1]),
                                (1, ["switch", "protect"], [.1, .4])]) is None
