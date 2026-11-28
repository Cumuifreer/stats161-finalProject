from collections import Counter

import numpy as np
import torch

from pokemon_agent.research_policy import crossed_terminal_labels as labels
from pokemon_agent.research_policy import crossed_terminal_train as crossed
from pokemon_agent.research_policy.crossed_terminal_matches import Review
from pokemon_agent.research_policy.pikapro_entities import EntityPolicy, INPUTS


def test_crossed_histogram_preserves_each_style_and_repeat_half(monkeypatch):
    monkeypatch.setattr(crossed.recipe, "BASE_FRAME", lambda *args: {"valid": np.array([True, True, False])})
    values = np.zeros((4, 4, 2, 2), dtype=float)
    values[0, :, 1, 0] = 1.
    values[1, :2, 0, 0] = 1.
    values[1, 2:, 1, 0] = .5
    row = {"groups": [{"style": i} for i in range(4)], "weights": [.25] * 4,
           "values": values.tolist(), "seeds": list(range(4)), "turn": 1}
    result = crossed.frame(row, "train", "p1")["crossed_histogram"]
    assert (result[0, 0, :, 4] == 1).all()
    assert result[0, 1, 0, 0] == result[0, 1, 1, 3] == 1
    assert (result[0, 2:, :, 2] == 1).all()
    assert not result[1].any()


def test_reversing_actions_reverses_signed_probabilities_per_style():
    torch.manual_seed(59)
    model = crossed.CrossedDistribution(EntityPolicy(INPUTS, 1089, 32, 1)).eval()
    observation = torch.rand(2, INPUTS)
    choices = torch.tensor([[1, 2], [3, 8]])
    margins = torch.rand(2, 2, 2)
    with torch.inference_mode():
        normal = model.compare(observation, choices, margins)
        reversed_ = model.compare(observation, choices.flip(1), margins.flip(1))
    assert normal.shape == (2, 1, 4, 5)
    assert torch.allclose(normal, reversed_.flip(-1), atol=1e-6)


def test_course_review_keeps_only_two_candidates_and_uses_the_worst_style():
    class Fixed:
        def compare(self, obs, actions, margins):
            assert actions.tolist() == [[0, 2, 4]]
            logits = torch.full((1, 2, 4, 5), -20.)
            logits[..., 4] = 20.
            logits[0, 0, 1, 4] = -20.
            logits[0, 0, 1, 0] = 20.
            return logits

    review = Review.__new__(Review)
    review.model = Fixed()
    review.support = torch.as_tensor(crossed.recipe.SUPPORT)
    output = review(np.zeros(INPUTS), list(range(5)), np.array([[0., -.11, .03, -.33, -.02]]), "p1", None)
    assert np.array_equal(output, [0., -np.inf, -1., -np.inf, 1.])


def test_collection_crosses_each_reply_with_all_styles_and_matched_draws():
    class Worker:
        def call(self, action, *, setups, options, trials, budget_ms):
            assert action == "action-effect" and options == ["baseline", "a", "b"]
            assert len(setups) == 1 and budget_ms > 0
            assert len(trials) == 32
            assert Counter(t["style"] for t in trials) == {n: 8 for n in range(4)}
            assert len({tuple(t["seed"]) for t in trials}) == 4
            return {"pairs": len(trials), "outcomes": [[[.5, 0.] for _ in options] for _ in trials]}

    counts = Counter()
    setup = {"seat": "p1", "events": ["public"], "lineups": [["actor"], ["rival"]]}
    frame = (1, "p1", ["baseline", "a", "b", "filtered"], np.array([[0., -.04, -.11, -.25]]),
             np.ones(5), [0, 8, 15, 22], [(setup, ["A", "B", "C"], [.5, .4, .1])])
    result = labels.label(Worker(), frame, counts, "train")
    assert result["indices"] == [0, 8, 15]
    assert counts["usable_continuations"] == 96
    assert np.isclose(sum(result["weights"]), 1.)
