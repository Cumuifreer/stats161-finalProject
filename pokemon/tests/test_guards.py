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


# --- v4: more search worlds and LLM team preview --------------------------------
from collections import Counter

from pokemon_agent import preview_llm
from pokemon_agent.game import PREVIEW
from pokemon_agent.guards import search_worlds


def test_worlds_unchanged_without_setting(monkeypatch):
    monkeypatch.delenv("POKEMON_WORLDS", raising=False)
    assert search_worlds(at_bank(420), 2) == 2


def test_worlds_widen_only_with_enough_bank(monkeypatch):
    monkeypatch.setenv("POKEMON_WORLDS", "3")
    assert search_worlds(at_bank(420), 2) == 3
    assert search_worlds(at_bank(150), 2) == 2
    monkeypatch.setenv("POKEMON_WORLDS", "99")
    assert search_worlds(at_bank(420), 2) == 4


CARDS = {
    "incineroar": {"species": "Incineroar", "item": "Safety Goggles", "ability": "Intimidate",
                   "moves": ["Fake Out", "Knock Off", "Parting Shot", "Flare Blitz"]},
    "ironhands": {"species": "Iron Hands", "item": "Assault Vest", "ability": "Quark Drive",
                  "moves": ["Fake Out", "Close Combat", "Wild Charge", "Drain Punch"]},
    "tornadus": {"species": "Tornadus", "item": "Mental Herb", "ability": "Prankster",
                 "moves": ["Bleakwind Storm", "Taunt", "Tailwind", "Protect"]},
    "gyarados": {"species": "Gyarados", "item": "Sitrus Berry", "ability": "Intimidate",
                 "moves": ["Waterfall", "Earthquake", "Taunt", "Protect"]},
}
OPTIONS = [{"type": "select_lineup", "bring": ["incineroar", "ironhands", "tornadus", "gyarados"], "leads": l}
           for l in (["incineroar", "ironhands"], ["tornadus", "ironhands"], ["gyarados", "tornadus"])]
CHECKED = {"rows": [{"index": 1, "score": .40}, {"index": 0, "score": .37}, {"index": 2, "score": .10}]}


def preview_decision():
    team = [{"species": s} for s in ("incineroar", "ironhands", "tornadus", "gyarados")]
    return Decision(PREVIEW, {"team": team, "opponent_team": team}, tuple(OPTIONS))


class FakeInner:
    def __init__(self, pick):
        self.pick, self.cards, self.counts = pick, CARDS, Counter()

    def __call__(self, *args):
        return self.pick


class FakeService:
    available = True

    def __init__(self, content):
        self.content, self.records, self.bodies = content, [], []

    def request(self, body, phase, timeout):
        self.bodies.append(body)
        self.records.append({"phase": phase})
        return None if self.content is None else {"choices": [{"message": {"content": self.content}}]}


class FakePreview:
    opposition_forecast = ((OPTIONS[0], .6), (OPTIONS[1], .4))


def advise(content, mode="think"):
    service = FakeService(content)
    advisor = preview_llm.PreviewAdvisor(FakeInner(1), service, FakePreview(), mode)
    from time import perf_counter
    return advisor(preview_decision(), OPTIONS, [], CHECKED, perf_counter() + 30), service


def test_shortlist_keeps_near_best_only():
    assert preview_llm.shortlist(CHECKED, 1) == [(1, 0.0), (0, -0.03)]


def test_llm_can_switch_to_a_near_best_candidate():
    final, service = advise('thinking done {"id":"1","plan":"Fake Out plus Intimidate lead"}')
    assert final == 0 and service.records[-1]["changed"] is True
    body = service.bodies[0]
    assert body["thinking"]["type"] == "enabled" and "response_format" not in body
    state = __import__("json").loads(body["messages"][1]["content"])
    assert state["facts"]["our_intimidate"] == ["incineroar", "gyarados"]
    assert set(state["candidates"]) == {"0", "1"}


def test_invalid_or_missing_reply_keeps_simulator_pick():
    assert advise('{"id":"7"}')[0] == 1
    assert advise("no json here")[0] == 1
    assert advise(None)[0] == 1


def test_fast_mode_uses_json_without_thinking():
    _, service = advise('{"id":"0"}', mode="fast")
    assert service.bodies[0]["thinking"]["type"] == "disabled"
    assert service.bodies[0]["response_format"] == {"type": "json_object"}
