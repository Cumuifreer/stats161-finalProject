from collections import Counter

import numpy as np
import torch

from pokemon_agent.research_policy.battle_action_effect_data import label
from pokemon_agent.research_policy.battle_action_effect_train import centered, frame, objective
from pokemon_agent.research_policy.pikapro_entities import INPUTS


class MatchedWorker:
    def call(self, command, *, options, trials, **kwargs):
        assert command == "action-effect"
        assert len(options) == 3 and len(trials) == 4
        assert [option["choice"] for option in options] == [0, 1, 2]
        assert [case["seed"] for case in trials[:2]] == [case["seed"] for case in trials[2:]]
        return {"pairs": len(trials), "outcomes": [
            [[0., -.25], [1., 0.], [.5, .25]] for _ in trials]}


def test_action_effect_keeps_joint_move_candidates_coupled():
    base = {"seat": "p1", "events": [], "lineups": [[], []]}
    choices = [{"choice": i} for i in range(3)]
    source = (3, "p1", choices, np.array([[0., -.1, -.4]]), np.zeros(INPUTS),
              [2, 8, 71], [(base, [{}], [1.])])
    counts = Counter()
    record = label(MatchedWorker(), source, counts, "train")
    table = frame(record, "train", "p1")
    assert counts["usable_continuations"] == 12
    assert counts["labeled_options"] == 3
    np.testing.assert_array_equal(table["valid"], [True, True, True, False, False])
    np.testing.assert_allclose(table["target"][:3], [[0, -.25], [1, 0], [.5, .25]])


def test_differences_ignore_common_shift_and_mask_padded_moves():
    valid = torch.tensor([[True, True, False]])
    positions = torch.tensor([[.1, -.1, 42.]])
    assert torch.allclose(centered(positions, valid)[valid], centered(positions + 20, valid)[valid], atol=1e-6)
    target = torch.tensor([[[0., 0.], [1., .25], [0., 0.]]])
    matched = torch.tensor([[-2., 2., 0.]])
    wrong = -matched
    data = {"valid": valid, "target": target}
    assert objective(matched, positions, data, "paired") < objective(wrong, positions, data, "paired")
    assert objective(matched, positions, data, "paired") == objective(
        matched + torch.tensor([[0., 0., -500.]]), positions, data, "paired")
