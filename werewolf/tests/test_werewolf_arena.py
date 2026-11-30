from collections import Counter

import pytest

from research.arena import ROLES, ReferenceBot, Table, deal, play, plurality


@pytest.mark.parametrize("role", ROLES)
def test_offline_deal_and_match_are_repeatable(role):
    seat, roles = deal(103, role)
    assert roles[seat] == role
    assert Counter(roles) == {"villager": 10, "seer": 1, "wolf": 3}
    result = play(103, role, "disciplined", ReferenceBot(103, seat, "disciplined"))
    assert result == play(103, role, "disciplined", ReferenceBot(103, seat, "disciplined"))
    assert result["points"] == ((2 if result["win"] else -1) if role == "wolf" else int(result["win"]))


def test_table_views_preserve_hidden_roles_and_private_chat():
    seat, roles = deal(201, "seer")
    table = Table(roles)
    target = next(i for i, role in enumerate(roles) if role == "wolf")
    villager = roles.index("villager")
    table.checks[target] = "wolf"
    table.messages.append({"seq": 0, "sender": target, "recipients": [seat], "type": "chat", "content": "private"})
    assert "investigations" in table.view(seat, "night_seer").observation.lower()
    view = table.view(villager, "day_vote")
    assert not view.new_messages and "investigations" not in view.observation.lower()
    assert view.raw["game_state"]["vote_history"] == []
    assert {a.action_id: a.label for a in view.legal_actions}["14"] == "Abstain"
    assert table.view(seat, "day_vote").new_messages[0].content == "private"


def test_vote_ties_night_ties_and_stalling():
    assert plurality([7, 12, None]) is None
    assert plurality([7, 12, 8], night=True) == 7
    assert plurality([7, 12, 12], night=True) == 12
    table = Table(deal(105, "seer")[1], stalled=3)
    assert table.winner() == "wolf"
