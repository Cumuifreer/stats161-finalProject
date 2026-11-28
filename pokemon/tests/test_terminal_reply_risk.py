import numpy as np
import torch

from pokemon_agent.research_policy.terminal_reply_audit import select_threat, summarize
from pokemon_agent.research_policy.terminal_risk_fit import PayoffHead, loss_for


def test_held_terminal_draws_cannot_change_the_selected_threat():
    first = np.asarray([[[.8, .8], [.4, .4], [.2, .2]], [[.6, .6], [.5, .5], [.55, .55]]])
    chosen = select_threat(first)
    assert chosen == (0, 1, .2)
    held = np.asarray([[[.2, .2], [.3, .3], [.7, .7]], [[.8, .8], [.5, .5], [.1, .1]]])
    cases = [{"root": 20, "selected": {"probe": chosen[0], "reference": chosen[1], "first_split_risk": chosen[2]},
              "public_matrix": [first, held],
              "terminal_matrix": [[[[1, 1], [1, 1]], [[0, 0], [0, 0]]]]}]
    result = summarize(cases)
    assert result["public_first_split_admitted"] == 1
    assert result["public_confirmed"] == 0
    assert result["admitted_terminal_risk"]["overall"]["delta"] == 1


def test_terminal_payoff_head_scores_each_simultaneous_choice():
    torch.manual_seed(377)
    model = PayoffHead(8, 2).eval()
    context, ours, theirs = torch.rand(3, 8), torch.rand(3, 2, 8), torch.rand(3, 4, 8)
    result = model(context, ours, theirs)
    assert result.shape == (3, 2, 4, 2)
    swapped = model(context, ours, theirs[:, [1, 3, 0, 2]])
    assert torch.allclose(swapped, result[:, :, [1, 3, 0, 2]])
    assert torch.isfinite(loss_for(result, torch.full_like(result, .5)))
