from types import SimpleNamespace

import numpy as np
import torch

from pokemon_agent.research_policy.pikapro_entities import EntityPolicy, INPUTS, ROW
from pokemon_agent.research_policy.pikapro_role_lineup import RoleLineupValue


def test_role_scorer_has_ordered_leads_and_exchangeable_reserves():
    candidates = [(0, 1, 2, 3), (0, 1, 3, 2), (1, 0, 2, 3)]
    space = SimpleNamespace(joint_size=4, preview_order=candidates.__getitem__)
    with torch.random.fork_rng():
        torch.manual_seed(491)
        model = RoleLineupValue(EntityPolicy(INPUTS, 4, 16, 1), space, np.asarray([4, 5, 6])).eval()
        state = torch.randn(2, INPUTS)
    state[:, :12 * ROW:ROW] = 1.
    with torch.inference_mode():
        logits, _ = model(state)
        torch.testing.assert_close(logits[:, 0], logits[:, 1])
        assert not torch.allclose(logits[:, 0], logits[:, 2])
