from collections import Counter
from contextlib import contextmanager
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from pokemon_agent.research_policy import live_finalist_prior as review


FRAME = {"scores": [[0., -.1, -.3]], "options": ["frozen", "viable", "out of range"],
         "worlds": [{"setup": {"seat": "p1", "events": [], "lineups": []},
                     "mass": [1.], "replies": ["rival"]}], "turn": 2}


def test_action_and_equal_compute_shadow_receive_same_trials():
    calls = []

    class Pool:
        def run(self, setups, options, trials, deadline):
            assert deadline > perf_counter()
            assert options == ["frozen", "viable"]
            calls.append((setups, options, trials))
            return {"outcomes": [[[0., .1], [1., .2]]] * len(trials), "pairs": len(trials)}

    shadow = review.PriorTerminal(Pool(), act=False)
    active = review.PriorTerminal(Pool(), act=True)
    shadow_metrics, active_metrics = Counter(), Counter()
    assert shadow.review(FRAME, perf_counter() + 1., shadow_metrics) is None
    assert active.review(FRAME, perf_counter() + 1., active_metrics) == "viable"
    assert calls[0] == calls[1]
    assert shadow.used and active.used
    assert shadow_metrics["terminal_supported"] == active_metrics["terminal_supported"] == 1
    assert shadow_metrics["changed"] == 0 and active_metrics["changed"] == 1
    assert shadow_metrics["terminal_completed_paths"] == active_metrics["terminal_completed_paths"] == 8


def test_budget_and_partial_result_never_change_action():
    calls = []

    class Pool:
        def run(self, setups, options, trials, deadline):
            calls.append(trials)
            return {"reason": "wall_budget", "pairs": 1}

    terminal = review.PriorTerminal(Pool(), act=True)
    metrics = Counter()
    assert terminal.review(FRAME, perf_counter() + .05, metrics) is None
    assert not calls and metrics["terminal_no_time"] == 1
    assert terminal.review(FRAME, perf_counter() + 1., metrics) is None
    assert len(calls) == metrics["terminal_wall_budget"] == 1
    assert not terminal.used and not metrics["terminal_complete"]


def test_only_one_review_and_no_forced_replacements(monkeypatch):
    checked = []
    battle = SimpleNamespace(move_budget=4.6, _plan=lambda *args: "frozen")

    @contextmanager
    def capture(planner, log, frames):
        def plan(*args):
            checked.append(1)
            frames[log.round] = FRAME
            return "frozen"

        with patch.object(planner, "_plan", plan):
            yield

    class Pool:
        def run(self, setups, options, trials, deadline):
            return {"outcomes": [[[0., .1], [1., .2]]] * len(trials), "pairs": len(trials)}

    monkeypatch.setattr(review, "record_search", capture)
    terminal = review.PriorTerminal(Pool(), act=True)
    decision = SimpleNamespace(observation={"turn": 2}, seconds_left=50., bank_seconds_left=60.,
                               validate=lambda action: action)
    with review.attach(battle, terminal=terminal):
        assert battle._plan(decision, "p1", {"force_switch": True}, [], []) == "frozen"
        assert battle._plan(decision, "p1", {"force_switch": False}, [], []) == "viable"
        assert battle._plan(decision, "p1", {"force_switch": False}, [], []) == "frozen"
    assert checked == [1]
