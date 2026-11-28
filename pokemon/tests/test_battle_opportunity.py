import numpy as np

from pokemon_agent.research_policy.battle_opportunity import OpportunityReview, fit_ridge, predict, stable_targets
from pokemon_agent.research_policy.battle_opportunity_study import estimate


def test_stable_targets_need_both_halves_to_agree():
    draws = np.array([[.1, .1, 0., -.2, .01]] * 4 + [[.2, -.2, .2, -.1, .02]] * 4 + [[1.] * 5] * 8)
    average, stable = stable_targets(draws, .04)
    np.testing.assert_allclose(average, [.15, -.05, .1, -.15, .015])
    np.testing.assert_allclose(stable, [.15, 0., 0., -.15, 0.])


def test_ridge_weights_can_keep_pool_contributions_equal():
    original = fit_ridge(np.array([[0.], [1.]]), np.array([-.1, .1]), np.ones(2), .12)
    duplicate = fit_ridge(np.array([[0.], [0.], [0.], [1.]]), np.array([-.1, -.1, -.1, .1]),
                          np.array([1/3, 1/3, 1/3, 1.]), .12)
    menu = np.array([[0.], [.2], [1.]])
    np.testing.assert_allclose(predict(original, menu), predict(duplicate, menu), atol=1e-15)


def test_gain_includes_registered_pools_without_an_opportunity():
    stats = estimate([("a", True, .2, 2), ("a", True, .4, 3), ("b", False, 0., 5)], ["a", "b", "c"])
    assert stats["pools"] == 3
    assert stats["changes"] == 2
    assert np.isclose(stats["gain"], .1)


def test_live_review_abstains_on_unconfirmed_and_late_candidates():
    scorer = OpportunityReview.__new__(OpportunityReview)
    scorer.threshold, scorer.turns = .02, [1, 2]
    scorer.head = {"center": [0.] * 6, "scale": [1.] * 6,
                   "intercept": 0., "coefficients": [0.] * 5 + [1.]}
    scorer.review = lambda obs, indices, scores, seat, labels: np.linspace(.3, .6, len(indices))
    values = scorer(None, [1, 2, 3, 4], np.array([[0., -.6, -.01, -.09], [0., -.6, -.01, -.09]]), None, None)
    assert scorer.accepts(1)
    assert not scorer.accepts(3)
    np.testing.assert_allclose(values, [0., -np.inf, .15, .30])
