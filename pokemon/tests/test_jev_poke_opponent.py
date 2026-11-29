from pokemon_agent.game import BATTLE, PREVIEW, Decision
from pokemon_agent.research_policy.jev_poke_opponent import map_choice


def test_preview_preserves_lead_order_and_canonicalizes_bring_four():
    roster = ["Pikachu", "Charizard", "Farigiraf", "Gholdengo", "Umbreon", "Sneasler"]
    request = {"side": {"pokemon": [{"details": species + ", L50"} for species in roster]}}
    action = {"type": "select_lineup", "bring": ["charizard", "farigiraf", "gholdengo", "umbreon"],
              "leads": ["umbreon", "farigiraf"]}
    preview = Decision(PREVIEW, {}, (action,))
    assert map_choice(request, [{"kind": "team", "order": [5, 3, 2, 4, 1, 6]}], preview) is action
    assert map_choice(request, [{"kind": "team", "order": [5, 5, 2, 4, 1, 6]}], preview) is None


def test_battle_translates_slot_commands_and_rejects_forbidden_variants():
    request = {"side": {"pokemon": [{"details": "Sneasler, L50"}]},
               "active": [{"moves": [{"id": "helpinghand"}]}, None]}
    action = {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": "helpinghand", "target": -2},
              "slot_1": {"type": "switch", "species": "sneasler"}}
    decision = Decision(BATTLE, {}, (action,))
    move = {"kind": "move", "slot": 1, "moveIndex": 1, "target": "-2"}
    replacement = {"kind": "switch", "slot": 2, "teamIndex": 1}
    assert map_choice(request, [replacement, move], decision) is action
    assert map_choice(request, [replacement, move | {"mega": True}], decision) is None
    assert map_choice(request, [replacement, move | {"target": "+1"}], decision) is None

    sparse_action = action | {"slot_1": {"type": "pass"}}
    sparse = Decision(BATTLE, {}, (sparse_action,))
    assert map_choice(request, [move], sparse) is sparse_action
    assert map_choice(request, [move], decision) is None
