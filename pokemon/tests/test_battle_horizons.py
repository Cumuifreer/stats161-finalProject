from types import SimpleNamespace

import numpy as np
import torch

from pokemon_agent.game import BATTLE, PREVIEW
from pokemon_agent.research_policy import battle_horizons as horizons
from pokemon_agent.research_policy.battle_horizon_train import HorizonPolicy
from pokemon_agent.research_policy.pikapro_entities import EntityPolicy, INPUTS


def test_regular_turns_use_own_request_hp_and_public_faints():
    request = {"side": {"id": "p2", "pokemon": [
        {"condition": "5/10 par"}, {"condition": "10/10"}, {"condition": "0 fnt"},
        {"condition": "10/20"},
    ]}}
    evidence = {"own_proxy": {"pivot": {"request": request}}, "force_switch": False,
                "protocol_log": ["|faint|p1a: Murkrow", "|faint|p2b: Florges"]}
    battle = SimpleNamespace(phase=BATTLE, observation={"turn": 3})
    turn, fields = horizons.position(battle, "p2", evidence)
    assert turn == 3
    np.testing.assert_array_equal(fields, (.5, 1, 1))
    assert horizons.position(battle, "p2", evidence | {"force_switch": True}) is None
    assert horizons.position(SimpleNamespace(phase=PREVIEW), "p2", {}) is None


def test_auxiliary_values_censor_missing_exact_turns_and_keep_recovery():
    current = np.array([.625, 0, 1])
    values, mask = horizons.targets(2, current, {3: (.75, 0, 2), 6: (.5, 1, 3)})
    np.testing.assert_array_equal(mask, [True, False])
    np.testing.assert_array_equal(values, [[-.125, 0., .25], [0., 0., 0.]])


def test_action_value_inference_matches_training_and_keeps_joint_choices_separate():
    model = HorizonPolicy(EntityPolicy(INPUTS, 1089, 64, 1)).eval()
    obs = torch.zeros(2, INPUTS)
    selection = torch.tensor([[0, 28], [32, 728]])
    with torch.inference_mode():
        _, _, logits, labels = model(obs, selection)
        actual = model.probabilities(obs, selection)
    assert labels.shape == (2, 2, 6)
    assert torch.equal(logits.sigmoid(), actual)
    assert torch.equal(actual[:, 0], actual[:, 1])
