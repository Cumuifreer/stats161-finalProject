from types import SimpleNamespace

from pokemon_agent.research_policy import preview_cross_check as review


def test_showdown_confirmation_uses_matched_public_worlds_and_terminal_wins(monkeypatch):
    world = [{"id": i} for i in range(4)]
    rosters = {"team": [{"species": "a"}], "opponent_team": [{"species": "b"}]}
    monkeypatch.setattr(review, "publish_sets", lambda observation, cards: rosters)
    monkeypatch.setattr(review, "independent_draws", lambda decision, tag, count: list(range(count)))
    monkeypatch.setattr(review, "perf_counter", lambda: 0)
    seen = []

    def play(roster, lineup, opponent, seed, style, deadline):
        seen.append((roster, lineup, opponent, seed, style))
        return float(lineup == "candidate" and seed % 3 == 0)

    checker = review.ShowdownConfirmation(SimpleNamespace(cards={"a": "A", "b": "B"}, _play=play))
    assert checker(SimpleNamespace(observation={}), "anchor", "candidate", world, 1.)
    assert checker.counts["native_preview_cross_pairs"] == 8
    assert {row[3] for row in seen} == set(range(8))
    for before, after in zip(seen[::2], seen[1::2], strict=True):
        assert before[0] == after[0] == {"p1": ["A"], "p2": ["B"]}
        assert (before[1], after[1]) == ("anchor", "candidate")
        assert before[2:] == after[2:]
    assert checker.result["gain"] == 3 / 8


def test_showdown_confirmation_does_not_promote_partially_completed_matchups(monkeypatch):
    monkeypatch.setattr(review, "publish_sets", lambda *_: {"team": [], "opponent_team": []})
    monkeypatch.setattr(review, "independent_draws", lambda _, tag, count: list(range(count)))
    monkeypatch.setattr(review, "perf_counter", lambda: 0)

    def play(roster, lineup, opponent, seed, style, deadline):
        if seed == 1 and lineup == "candidate":
            raise TimeoutError
        return float(lineup == "candidate")

    checker = review.ShowdownConfirmation(SimpleNamespace(cards={}, _play=play))
    decision = SimpleNamespace(observation={})
    assert not checker(decision, "anchor", "candidate", [1, 2, 3], 1.)
    assert checker.result["status"] == "budget"
    assert checker.counts["native_preview_cross_pairs"] == 1
    checker.clear()
    assert checker.result is None and not checker.counts
