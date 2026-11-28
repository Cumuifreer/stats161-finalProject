from collections import defaultdict
from itertools import combinations
from time import perf_counter
from types import SimpleNamespace

from pokemon_agent.game import PREVIEW, Decision
from pokemon_agent.research_policy import preview_reserves


def test_reserve_review_keeps_ordered_leads_and_confirms_on_new_draws(monkeypatch):
    own, foe = list("abcdef"), list("ghijkl")
    board = {"team": [{"species": name} for name in own], "opponent_team": [{"species": name} for name in foe]}
    monkeypatch.setattr(preview_reserves, "publish_sets", lambda observation, _: observation)

    def lineup(bring, leads):
        return {"type": "select_lineup", "bring": list(bring), "leads": list(leads)}

    choices = [lineup([*own[:2], *reserves], own[:2]) for reserves in combinations(own[2:], 2)]
    choices.append(lineup(own[:4], own[:2][::-1]))
    picked, anchor = choices[3], choices[0]
    opponent = [(lineup(team, team[:2]), 1. / 3) for team in list(combinations(foe, 4))[:3]]
    calls = defaultdict(list)

    def play(rosters, ours, theirs, seed, style, deadline):
        assert rosters == {"p1": own, "p2": foe}
        assert ours["leads"] == anchor["leads"]
        calls[tuple(seed)].append((ours, theirs, style))
        return float(ours == picked)

    review = preview_reserves.ReserveReview(SimpleNamespace(cards={name: name for name in (*own, *foe)}, _play=play))
    decision = Decision(PREVIEW, board, tuple(choices))
    assert review(decision, anchor, opponent, perf_counter() + 10) is picked
    assert sorted(map(len, calls.values())) == [2] * 6 + [6] * 3
    assert all(len({(tuple(other["bring"]), style) for _, other, style in group}) == 1 for group in calls.values())
    assert review.counts["reserve_screened"] == review.counts["reserve_confirmed"] == review.counts["reserve_changes"] == 1
    assert review(decision, anchor, opponent, perf_counter() - 1) is anchor
