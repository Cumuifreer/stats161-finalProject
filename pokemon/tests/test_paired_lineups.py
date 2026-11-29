from itertools import permutations
import json
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from pokemon_agent.research_policy.pikapro_paired_lineups import LineupMenu, LineupReranker, evaluate_holdout, target


def test_reranker_uses_only_distinct_anchor_lineups_and_can_stay_at_anchor():
    orders = list(permutations(range(6), 4))
    space = SimpleNamespace(joint_size=3, preview_order=orders.__getitem__)
    allowed = np.arange(3 + len(orders))
    anchor_index = orders.index((1, 0, 3, 2)) + space.joint_size
    anchor_scores = torch.arange(len(allowed), dtype=torch.float32) / 100
    anchor_scores[anchor_index] = 20
    choices = LineupMenu(space, allowed)(anchor_scores[None, :])[0]
    actual = [orders[i - space.joint_size] for i in choices.tolist()]
    assert actual[0] == (1, 0, 2, 3)
    assert {order[:2] for order in actual[:6]} == {(1, 0)}
    assert len({order[:2] for order in actual[6:]}) == 6

    class Model(nn.Module):
        def __init__(self, scores):
            super().__init__()
            self.scores = scores

        def forward(self, _):
            return self.scores, torch.tensor(0.)

    values = torch.zeros_like(anchor_scores)
    excluded = next(i for i in allowed[space.joint_size:] if i not in choices.tolist())
    values[excluded] = 100
    ranker = LineupReranker(Model(anchor_scores), Model(values), space, allowed)
    assert ranker(torch.zeros(4))[0].argmax() == choices[0]
    values[choices[6]] = .20
    assert ranker(torch.zeros(4))[0].argmax() == choices[6]


def test_panel_evidence_drops_truncated_pairs_and_serializes():
    outcomes = np.array([[[[0., 1.], [np.nan, 0.]]],
                         [[[1., 1.], [0., 1.]]]], dtype=np.float32)
    assert target(outcomes).tolist() == [[0., 1.], [0., .5]]
    report = evaluate_holdout(outcomes, np.array([1, 1]))
    assert report["shift"] == .75
    assert json.loads(json.dumps(report)) == report
