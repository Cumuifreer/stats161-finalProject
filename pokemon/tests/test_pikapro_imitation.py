from types import SimpleNamespace

import numpy as np

from pokemon_agent.game import BATTLE, PREVIEW
from pokemon_agent.research_policy import pikapro_imitation
from pokemon_agent.research_policy.pikapro_matches import action_features


def test_teacher_keeps_pre_submission_observation_and_mask(monkeypatch):
    class Session:
        needs_action = True
        obs = np.array([1., .7])
        mask = np.array([False, True, True])

        def choice(self, ids):
            assert ids == [1]
            self.mask.fill(False)
            self.obs.fill(0)
            return "team 1234"

    demo = pikapro_imitation.Demonstration(None, None, {}, None, np.arange(3), {}, "joint")
    request = {"side": {"pokemon": [{"details": name} for name in ("A", "B", "C", "D")]}}
    demo.channel = SimpleNamespace(receive=lambda *_: request, session=Session())
    monkeypatch.setattr(pikapro_imitation, "compile_choice", lambda *_: 1)
    selected = {"type": "select_lineup", "leads": ["a", "b"], "bring": ["a", "b", "c", "d"]}
    demo.record(SimpleNamespace(phase=PREVIEW, observation={}), "p1", {}, selected)
    observation, _, packed, label, _ = demo.rows[0]
    assert np.allclose(observation, [1., .7], atol=.001)
    assert np.unpackbits(packed, count=3).tolist() == [0, 1, 1]
    assert label == 1


def test_move_tokens_are_aligned_to_each_request_slot():
    vocabulary = {"species:incineroar": 1, "species:rillaboom": 2, "move:taunt": 3, "move:partingshot": 4}
    decision = SimpleNamespace(phase=BATTLE, observation={"active": [{"species": "incineroar"}, None],
                                                          "opponents": [None, {"species": "rillaboom"}]})
    a = action_features(vocabulary, decision, {"active": [{"moves": [{"id": "partingshot"}]}, None]})
    b = action_features(vocabulary, decision, {"active": [None, {"moves": [{"id": "taunt"}]}]})
    assert a.tolist() == [1, 0, 0, 2, 4, 0, 0, 0, 0, 0, 0, 0]
    assert b.tolist() == [1, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 0]
