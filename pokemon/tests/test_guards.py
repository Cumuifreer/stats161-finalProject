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


# --- v2: situational options -------------------------------------------------
from pokemon_agent.guards import option_notes, situational_options

PHYS = {"base_power": 100, "category": "physical", "target": "normal"}
INFO = ({"wildcharge": PHYS, "drainpunch": PHYS},
        {"moonblast": {"base_power": 95, "category": "special", "target": "normal"}})


def battle(atk=0, foe_hp=(1.0, 1.0), actions=()):
    active = [{"species": "ironhands", "hp": 1.0, "boosts": {"atk": atk}},
              {"species": "fluttermane", "hp": 1.0, "boosts": {}}]
    opponents = [{"species": "gyarados", "hp": foe_hp[0]}, {"species": "kingambit", "hp": foe_hp[1]}]
    return Decision(BATTLE, {"turn": 3, "active": active, "opponents": opponents}, tuple(actions), INFO)


def pair(left, right):
    return {"type": "doubles_turn", "slot_0": left, "slot_1": right}


ON_KINGAMBIT = pair(move("wildcharge", 2), move("moonblast", 2))
ON_GYARADOS = pair(move("wildcharge", 1), move("moonblast", 2))
SWITCH_OUT = pair({"type": "switch", "species": "baxcalibur"}, move("moonblast", 2))
ALL = (ON_KINGAMBIT, ON_GYARADOS, SWITCH_OUT)


def ready(decision):
    tracker = FieldTracker()
    tracker.update(decision)
    return tracker


def test_finish_option_offered_for_low_hp_foe():
    decision = battle(foe_hp=(0.11, 0.76), actions=ALL)
    review = [(ALL, [0.50, 0.42, 0.10])]
    options = situational_options(review, ON_KINGAMBIT, decision, ready(decision))
    assert [(a, reason) for a, _, reason in options] == [(ON_GYARADOS, "finish")]
    assert any("gyarados at 11% HP" in note for note in option_notes(ON_GYARADOS, decision))
    assert any("untouched" in note for note in option_notes(ON_KINGAMBIT, decision))


def test_finish_option_skipped_when_too_costly():
    decision = battle(foe_hp=(0.11, 0.76), actions=ALL)
    review = [(ALL, [0.50, 0.20, 0.10])]
    assert situational_options(review, ON_KINGAMBIT, decision, ready(decision)) == []


def test_reset_option_offered_for_dropped_attacker():
    decision = battle(atk=-3, actions=ALL)
    review = [(ALL, [0.50, 0.30, 0.40])]
    options = situational_options(review, ON_KINGAMBIT, decision, ready(decision))
    assert [(a, reason) for a, _, reason in options] == [(SWITCH_OUT, "reset")]
    assert any("Attack -3" in note for note in option_notes(ON_KINGAMBIT, decision))


def test_nothing_offered_in_normal_positions():
    decision = battle(actions=ALL)
    review = [(ALL, [0.50, 0.49, 0.48])]
    assert situational_options(review, ON_KINGAMBIT, decision, ready(decision)) == []


# --- v3: optional longer search ------------------------------------------------
from pokemon_agent.guards import search_budget


def at_bank(bank):
    return Decision(BATTLE, {"turn": 2, "active": []}, (FAKE,), bank_seconds_left=bank)


def test_budget_unchanged_without_setting(monkeypatch):
    monkeypatch.delenv("POKEMON_MOVE_BUDGET", raising=False)
    assert search_budget(at_bank(420), 4.6) == 4.6


def test_budget_extends_with_full_bank(monkeypatch):
    monkeypatch.setenv("POKEMON_MOVE_BUDGET", "8")
    assert search_budget(at_bank(420), 4.6) == 8


def test_budget_shrinks_as_bank_drains_but_never_below_default(monkeypatch):
    monkeypatch.setenv("POKEMON_MOVE_BUDGET", "8")
    assert search_budget(at_bank(120), 4.6) == 6
    assert search_budget(at_bank(70), 4.6) == 4.6


def test_budget_ignores_bad_or_huge_values(monkeypatch):
    monkeypatch.setenv("POKEMON_MOVE_BUDGET", "abc")
    assert search_budget(at_bank(420), 4.6) == 4.6
    monkeypatch.setenv("POKEMON_MOVE_BUDGET", "60")
    assert search_budget(at_bank(420), 4.6) == 9.0
