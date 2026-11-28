from types import SimpleNamespace

import numpy as np
import pytest

from pokemon_agent.game import BATTLE
from pokemon_agent.research_policy import live_finalist_labels
from pokemon_agent.research_policy.live_finalist_capture import ActionLog, validate_game
from pokemon_agent.research_policy.live_finalist_fit import select
from pokemon_agent.research_policy.live_finalist_public_redraw import propose


def test_join_uses_engine_batch_instead_of_turn():
    log = ActionLog()
    decision = SimpleNamespace(phase=BATTLE, observation={"turn": 2})
    view = lambda seat: {"seat": seat}
    log.advance("start", {"views": [view("p2")]})
    log.record("p2", decision, "forced replacement")
    log.advance("choose", {"views": [view("p1"), view("p2")]})
    log.record("p1", decision, "own choice")
    log.advance("choose", {"views": [view("p2")]})
    log.record("p2", decision, "simultaneous reply")
    log.advance("choose", {"ended": True})
    game = {"actor": "p1", "counts": {"p1": {BATTLE: 1}, "p2": {BATTLE: 2}}}
    captures = {2: {"turn": 2, "options": ["own choice", "alternate"]}}
    assert validate_game(game, log.trace, captures)[0]["observed_reply"] == "simultaneous reply"
    captures[2]["options"].reverse()
    with pytest.raises(RuntimeError, match="move executed"):
        validate_game(game, log.trace, captures)


def test_matched_world_uses_equal_rollout_draws(monkeypatch):
    def move(name):
        return {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": name, "target": 0},
                "slot_1": {"type": "pass"}}

    def world(legal):
        return {"setup": {"seat": "p1", "events": [], "lineups": [["a"], ["b"]]},
                "views": [{"seat": "p2", "raw": legal, "templates": []}],
                "replies": [move("protect")], "mass": [1.]}

    monkeypatch.setattr(live_finalist_labels, "make_decision",
                        lambda phase, actions, templates, who: SimpleNamespace(actions=actions))
    observed = move("tackle")
    worlds, trials = live_finalist_labels.trials_for(
        [world([move("protect")]), world([observed, move("protect")])], observed, 4, [0, 3], "calibration")
    assert len(worlds) == 1 and len(trials) == 16
    for before, after in zip(trials[::2], trials[1::2], strict=True):
        assert before["seed"] == after["seed"] and before["hp"] == after["hp"]
        assert before["reply"] == observed and after["reply"] == move("protect")


def test_selector_locks_first_positive_window_before_scoring():
    rows = [{"x": np.array([[.1], [.2]]), "targets": np.array([[.4, .5], [-.6, -.5]])},
            {"x": np.array([[.9]]), "targets": np.array([[1., 1.]])}]
    assert select(rows, lambda x: x[:, 0], .15).tolist() == [-.6, -.5]
    assert select(rows, lambda x: x[:, 0], .95) is None


def test_public_selector_samples_every_confirmed_world():
    class Worker:
        def call(self, command, **data):
            assert command == "action-effect"
            assert len(data["setups"]) == 2
            assert [trial["world"] for trial in data["trials"]] == [0] * 4 + [1] * 4
            assert [trial["reply"] for trial in data["trials"]] == ["left"] * 4 + ["right"] * 4
            return {"outcomes": [[[0., .1], [1., .2]]] * 8}

    worlds = [{"setup": {"seat": "p1", "events": [], "lineups": [["own"], [reply]]},
               "replies": [reply], "mass": [1.]} for reply in ("left", "right")]
    assert propose(Worker(), worlds, ["original", "alternative"], .1) == (1, 16, None)
