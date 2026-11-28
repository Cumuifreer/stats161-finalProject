import numpy as np

from pokemon_agent.research_policy.battle_finalist_probe import alternative, supports
from pokemon_agent.research_policy.battle_finalist_probe_audit import allocate, score


def test_alternative_must_be_near_the_confirmed_search_choice_across_worlds():
    scores = np.asarray([[0., .12, -.14, -.25], [0., -.45, -.19, -.15]])
    assert alternative(scores) == 2


def test_probe_rejects_harm_in_one_world_despite_positive_pooled_result():
    groups = [{"world": w, "style": s} for w in (0, 1) for s in (0, 3)]
    weights = np.full(4, .25)
    assert not supports(np.asarray([1., 1., -.5, -.5]), groups, weights)
    assert supports(np.asarray([1., 0., .5, 0.]), groups, weights)


def test_allocation_matches_budget_without_looking_at_endpoint_draws():
    decisions = np.asarray([[0., 0., 0., 0., 1., 1.], [1., 0., -.5, 0., 1., 1.]])
    weights = np.asarray([.25, .75])
    _, allocated = allocate(decisions[:, :4], weights)
    assert allocated.sum() == 4 and (allocated >= 1).all()
    frame = {"effects": decisions, "weights": weights, "pair_ms": np.ones_like(decisions),
             "scenarios": [{"world": 0, "style": s} for s in (0, 3)],
             "seeds": [{"seed": [i, 0, 0, 0]} for i in range(6)]}
    comparison = score(frame)
    assert [x[:3] for x in comparison["one_per_scenario"]] == [(1., True, 2), (.375, True, 2)]
    assert all(x[2] == 4 for name in ("balanced", "adaptive") for x in comparison[name])
