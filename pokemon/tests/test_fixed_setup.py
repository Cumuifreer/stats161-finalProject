from types import SimpleNamespace

import pytest

from pokemon_agent.game import BATTLE, DRAFT, PREVIEW, Decision
from pokemon_agent.planning_bench import Challenger
from pokemon_agent.research_policy.reply_guard_fixed_setup import OpeningReplay


def test_replayed_setup_validates_each_legal_menu_and_observes_only_own_lineup():
    policy = object.__new__(Challenger)
    seen = []
    policy.battle = SimpleNamespace(observe_preview=lambda decision, action: seen.append((decision, action)))
    pick = {"type": "draft_pick", "card_id": "vgc-pikachu"}
    lineup = {"type": "select_lineup", "bring": ["pikachu", "charizard", "sneasler", "gyarados"],
              "leads": ["pikachu", "gyarados"]}
    forecast = (({"type": "select_lineup", "bring": ["raichu", "ditto", "clefable", "pelipper"],
                  "leads": ["pelipper", "raichu"]}, 1.),)
    replay = OpeningReplay(policy, ["vgc-pikachu", "vgc-charizard"], lineup, forecast)
    assert replay(Decision(DRAFT, {}, (pick,))) is pick
    with pytest.raises(ValueError):
        replay(Decision(DRAFT, {}, (pick,)))
    preview = Decision(PREVIEW, {}, (lineup,))
    assert replay(preview) is lineup
    assert seen == [(preview, lineup)]
    assert policy.battle.opening_forecast is forecast


def test_public_history_replay_uses_fixed_preview_and_real_battle_handler():
    selected = {"type": "select_lineup", "bring": ["pikachu", "raichu", "clefable", "sneasler"],
                "leads": ["pikachu", "raichu"]}
    seen = []
    policy = SimpleNamespace(choose_with_public_history=lambda *args: seen.append(args))
    replay = OpeningReplay(policy, [], selected)
    assert replay.choose_with_public_history(Decision(PREVIEW, {}, (selected,)), "p1", {}) is selected
    evidence = {"events": []}
    decision = Decision(BATTLE, {}, ())
    replay.choose_with_public_history(decision, "p1", evidence)
    assert seen == [(decision, "p1", evidence)]
