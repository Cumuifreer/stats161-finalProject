from pokemon_agent.game import BATTLE, Decision
from pokemon_agent.guards import FieldTracker, hard_issues, repair, warnings


def mon(species):
    return {"species": species, "hp": 1.0, "boosts": {}}


def move(move_id, target=0):
    return {"type": "move", "move_id": move_id, "target": target}


def turn(number, left, right, actions):
    return Decision(BATTLE, {"turn": number, "active": [mon(left), mon(right)]}, tuple(actions))


FAKE = {"type": "doubles_turn", "slot_0": move("fakeout", 1), "slot_1": move("rockslide")}
SLASH = {"type": "doubles_turn", "slot_0": move("flareblitz", 1), "slot_1": move("rockslide")}
GUARD = {"type": "doubles_turn", "slot_0": move("protect"), "slot_1": move("rockslide")}
ACTIONS = (FAKE, SLASH, GUARD)


def test_fake_out_allowed_on_first_turn_only():
    tracker = FieldTracker()
    first = turn(1, "incineroar", "landorustherian", ACTIONS)
    tracker.update(first)
    assert hard_issues(FAKE, first, tracker) == []
    tracker.record(SLASH, first)
    second = turn(2, "incineroar", "landorustherian", ACTIONS)
    tracker.update(second)
    assert hard_issues(FAKE, second, tracker)


def test_new_entry_resets_first_turn():
    tracker = FieldTracker()
    tracker.update(turn(1, "garchomp", "landorustherian", ACTIONS))
    # Forced replacement offers only switches: it must not stamp the entry turn.
    forced = Decision(BATTLE, {"turn": 3, "active": [None, mon("landorustherian")]},
                      ({"type": "doubles_turn", "slot_0": {"type": "switch", "species": "incineroar"},
                        "slot_1": {"type": "pass"}},))
    tracker.update(forced)
    fresh = turn(4, "incineroar", "landorustherian", ACTIONS)
    tracker.update(fresh)
    assert tracker.turns_on_field(fresh) == [1, 4]
    assert hard_issues(FAKE, fresh, tracker) == []


def test_repair_prefers_planner_ranked_alternative():
    tracker = FieldTracker()
    tracker.update(turn(1, "incineroar", "landorustherian", ACTIONS))
    late = turn(5, "incineroar", "landorustherian", ACTIONS)
    tracker.update(late)
    review = [((FAKE, SLASH, GUARD), [0.9, 0.7, 0.2])]
    action, reason = repair(FAKE, late, tracker, review)
    assert action == SLASH and "fakeout" in reason


def test_repair_without_review_swaps_only_failing_slot():
    tracker = FieldTracker()
    tracker.update(turn(1, "incineroar", "landorustherian", ACTIONS))
    late = turn(2, "incineroar", "landorustherian", ACTIONS)
    tracker.update(late)
    action, reason = repair(FAKE, late, tracker, [])
    assert reason and action["slot_1"] == FAKE["slot_1"] and action["slot_0"]["move_id"] != "fakeout"


def test_repair_keeps_good_action():
    tracker = FieldTracker()
    first = turn(1, "incineroar", "landorustherian", ACTIONS)
    tracker.update(first)
    assert repair(SLASH, first, tracker, []) == (SLASH, None)


def test_consecutive_protect_is_a_warning_not_a_block():
    tracker = FieldTracker()
    first = turn(1, "incineroar", "landorustherian", ACTIONS)
    tracker.update(first)
    tracker.record(GUARD, first)
    second = turn(2, "incineroar", "landorustherian", ACTIONS)
    tracker.update(second)
    assert warnings(GUARD, second, tracker) and hard_issues(GUARD, second, tracker) == []
