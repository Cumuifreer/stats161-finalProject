from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from pokemon_agent.research_policy import paired_terminal_distribution_qualification as qualification
from pokemon_agent.research_policy.paired_terminal_distribution_data_scale import nested
from pokemon_agent.research_policy.paired_terminal_distribution_qualification_audit import comparisons


@pytest.mark.parametrize("active,expected", [(True, "alternate"), (False, "original")])
def test_matched_review_uses_full_search_and_stops_after_its_first_proposal(monkeypatch, active, expected):
    looked_at = []
    monkeypatch.setattr(qualification, "native_options", lambda *args: ("visible", [0, 1]))
    battle = SimpleNamespace(move_budget=1., our_roster=[], _score=lambda *args: np.array([0., -.1]))

    def search(decision, *args):
        assert decision.seconds_left == 50. and battle.move_budget == 1.
        battle._score(0, "p1", ["original", "alternate"], [], 0, 2)
        return "original"

    def review(obs, indices, scores, seat, labels):
        looked_at.append((obs, indices))
        return np.array([0., .12])

    review.act, review.threshold = active, .04
    battle._plan = search
    decision = SimpleNamespace(observation={"turn": 1}, seconds_left=50., bank_seconds_left=50.,
                               validate=lambda action: action)
    counts = Counter()
    with qualification.attach(battle, review, None, None, {}, counts):
        assert battle._plan(decision, "p1", {"force_switch": True}, None, None) == "original"
        assert battle._plan(decision, "p1", {"force_switch": False}, None, None) == expected
        assert battle._plan(decision, "p1", {"force_switch": False}, None, None) == "original"
    assert looked_at == [("visible", [0, 1])]
    assert counts["proposed"] == 1
    assert counts["changed"] == int(active)
    assert battle._plan is search


def test_late_model_output_cannot_change_a_legal_move(monkeypatch):
    time = iter([10., 10.6, 10.65, 10.83])
    monkeypatch.setattr(qualification, "perf_counter", lambda: next(time))
    monkeypatch.setattr(qualification, "native_options", lambda *args: ("visible", [0, 1]))
    battle = SimpleNamespace(move_budget=1., our_roster=[], _score=lambda *args: np.array([0., -.1]))

    def search(*args):
        battle._score(0, "p1", ["original", "alternate"], [], 0, 2)
        return "original"

    def review(*args):
        return np.array([0., .24])

    review.act, review.threshold = True, .04
    battle._plan = search
    decision = SimpleNamespace(observation={"turn": 1}, seconds_left=50., bank_seconds_left=50.)
    counts = Counter()
    with qualification.attach(battle, review, None, None, {}, counts):
        assert battle._plan(decision, "p1", {"force_switch": False}, None, None) == "original"
    assert counts["late_inference"] == 1
    assert counts["proposed"] == counts["changed"] == 0


def test_capacity_comparison_subtracts_each_sizes_own_shadow():
    wins = [np.array([[2, 1, 2, 0, 1], [2, 1, 2, 0, 1]])]
    audit = comparisons(wins, np.random.default_rng(0))
    assert audit["100m active versus 12m active"]["gain"] == -.5
    assert audit["100m versus 12m, adjusted by each shadow"]["gain"] == 0.


def test_data_scale_counts_unique_pools_and_nests_within_each_opponent():
    rows = [(f"{rival}-{pool}", rival, i) for rival in ["a", "b"] for pool in range(8) for i in range(3)]
    subsets = nested(rows, 10, [4, 2])
    for rival in ("a", "b"):
        assert len(subsets[4][rival]) == 2
        assert len(subsets[2][rival]) == 4
        assert subsets[4][rival] == subsets[2][rival][:2]
        assert all(pool.startswith(rival) for pool in subsets[2][rival])
