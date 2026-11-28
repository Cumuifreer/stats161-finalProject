from collections import Counter

import pytest

from pokemon_agent.draft_bundles import DraftBundles
from pokemon_agent.game import DRAFT, Decision
from pokemon_agent.research_policy.complete_bundles import CompleteBundles


@pytest.mark.parametrize("planned,previous,should_review", (
    (False, "actual-first", True),
    (False, "different-first", False),
    (True, "actual-first", False),
))
def test_second_pick_only_reviews_an_uncommitted_matching_pair(monkeypatch, planned, previous, should_review):
    candidate = object.__new__(CompleteBundles)
    candidate.counts = Counter()
    candidate.second = candidate.pending = None
    first, greedy, reviewed = ({"type": DRAFT, "card_id": card} for card in ("actual-first", "greedy", "reviewed"))
    calls = []

    def original(self, decision):
        if decision.observation["pick"] == 2:
            self.counts["reviewed"] += 1
            if planned:
                self.second = (3, first["card_id"], greedy["card_id"])
            return first
        self.second = None
        return greedy

    def followup(self, decision, anchor, _):
        calls.append((decision, anchor))
        return decision.validate(reviewed)

    monkeypatch.setattr(DraftBundles, "__call__", original)
    monkeypatch.setattr(CompleteBundles, "confirm_second", followup)
    assert candidate(Decision(DRAFT, {"pick": 2, "picked": []}, (first,))) == first
    second = Decision(DRAFT, {"pick": 3, "picked": [{"card_id": previous}]}, (greedy, reviewed))
    assert candidate(second) == (reviewed if should_review else greedy)
    assert calls == ([(second, greedy)] if should_review else [])
    assert candidate.pending is None
