import json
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


# --- v5: type immunity ---------------------------------------------------
from types import SimpleNamespace

from pokemon_agent.guards import immune, immunity_issues

SINGLE = {"base_power": 95, "priority": 0, "target": "normal"}


def board(own, foes, info, fields=()):
    return SimpleNamespace(observation={"active": own, "opponents": foes, "fields": list(fields)},
                           move_info=info)


def foe(species, types, hp=1.0, ability=""):
    return {"species": species, "types": types, "hp": hp, "ability": ability}


def test_ground_move_into_flying_is_blocked():
    # Replay of a real game: High Horsepower aimed at Gyarados while Gholdengo was low.
    dec = board([{"ability": "intimidate"}, {"ability": "quarkdrive"}],
                [foe("gyarados", ["water", "flying"], 0.64), foe("gholdengo", ["steel", "ghost"], 0.41)],
                [{"fakeout": {"base_power": 40, "priority": 3, "target": "normal"}}, {"highhorsepower": SINGLE}])
    action = {"slot_0": {"type": "move", "move_id": "fakeout", "target": 1},
              "slot_1": {"type": "move", "move_id": "highhorsepower", "target": 1}}
    assert immunity_issues(action, dec)
    action["slot_1"]["target"] = 2
    assert not immunity_issues(action, dec)


def test_partner_priority_finish_allows_retarget():
    # Replay: Aqua Jet finishes a 6% Flutter Mane, Body Press then retargets.
    dec = board([{}, {}], [foe("ironhands", ["fighting", "electric"]), foe("fluttermane", ["ghost", "fairy"], 0.06)],
                [{"aquajet": {"base_power": 40, "priority": 1, "target": "normal"}}, {"bodypress": {"base_power": 80, "priority": 0, "target": "normal"}}])
    action = {"slot_0": {"type": "move", "move_id": "aquajet", "target": 2},
              "slot_1": {"type": "move", "move_id": "bodypress", "target": 2}}
    assert not immunity_issues(action, dec)


def test_abilities_spread_moves_and_unknown_moves():
    assert immune("earthquake", {}, foe("x", ["steel"], ability="levitate"))
    assert immune("flareblitz", {}, foe("x", ["grass"], ability="flashfire"))
    assert not immune("fakeout", {"ability": "scrappy"}, foe("x", ["ghost"]))
    assert immune("hypervoice", {}, foe("x", ["ghost"]))
    assert not immune("hypervoice", {"ability": "pixilate"}, foe("x", ["ghost"]))
    assert not immune("highhorsepower", {}, foe("x", ["flying"]), fields=["gravity"])
    assert not immune("mysterymove", {}, foe("x", ["ghost"]))
    dec = board([{}, {}], [foe("a", ["flying"]), foe("b", ["fire"])],
                [{"earthquake": {"base_power": 100, "priority": 0, "target": "alladjacent"}}, {}])
    assert not immunity_issues({"slot_0": {"type": "move", "move_id": "earthquake", "target": 0}}, dec)


# --- v7: type effectiveness notes ----------------------------------------
from pokemon_agent.guards import effect_notes, effectiveness


def test_effectiveness_values():
    flutter = foe("fluttermane", ["ghost", "fairy"])
    assert effectiveness("kowtowcleave", {}, flutter) == 1.0
    assert effectiveness("ironhead", {}, flutter) == 2.0
    assert effectiveness("closecombat", {}, flutter) == 0.0
    assert effectiveness("freezedry", {}, foe("x", ["water", "ground"])) == 4.0
    assert effectiveness("unknownmove", {}, flutter) is None


def test_notes_point_to_better_typed_attack():
    # Replay of a real game: Kingambit chose Kowtow Cleave into Flutter Mane although Iron Head is super effective.
    moves = {"kowtowcleave": {"base_power": 85, "priority": 0, "target": "normal"},
             "ironhead": {"base_power": 80, "priority": 0, "target": "normal"},
             "suckerpunch": {"base_power": 70, "priority": 1, "target": "normal"}}
    dec = board([{"species": "chiyu"}, {"species": "kingambit", "types": ["dark", "steel"]}],
                [foe("fluttermane", ["ghost", "fairy"]), foe("sylveon", ["fairy"])], [{}, moves])
    notes = effect_notes({"slot_1": {"type": "move", "move_id": "kowtowcleave", "target": 1}}, dec)
    assert notes == ["kowtowcleave -> fluttermane: neutral (x1); ironhead would be super effective (x2)"]
    notes = effect_notes({"slot_1": {"type": "move", "move_id": "ironhead", "target": 2}}, dec)
    assert notes == ["ironhead -> sylveon: super effective (x2)"]


# --- v8: the LLM may not switch to a type downgrade -------------------------
from pokemon_agent.guards import downgrades


def test_downgrade_detected_but_priority_moves_exempt():
    moves = {"kowtowcleave": {"base_power": 85, "priority": 0, "target": "normal", "category": "physical"},
             "ironhead": {"base_power": 80, "priority": 0, "target": "normal", "category": "physical"},
             "suckerpunch": {"base_power": 70, "priority": 1, "target": "normal", "category": "physical"}}
    dec = board([{}, {"types": ["dark", "steel"]}], [foe("fluttermane", ["ghost", "fairy"]), foe("x", ["water"])],
                [{}, moves])
    assert downgrades({"slot_1": {"type": "move", "move_id": "kowtowcleave", "target": 1}}, dec)
    assert not downgrades({"slot_1": {"type": "move", "move_id": "suckerpunch", "target": 1}}, dec)
    assert not downgrades({"slot_1": {"type": "move", "move_id": "ironhead", "target": 1}}, dec)


def test_downgrade_ignores_other_category_and_low_hp():
    # Iron Valiant on this platform is a special attacker: physical Close Combat is no better than Moonblast.
    moves = {"moonblast": {"base_power": 95, "priority": 0, "target": "normal", "category": "special"},
             "closecombat": {"base_power": 120, "priority": 0, "target": "normal", "category": "physical"}}
    dec = board([{}, {"types": ["fairy", "fighting"]}], [foe("archaludon", ["steel", "dragon"]), foe("x", ["water"], 0.2)],
                [{}, moves])
    assert not downgrades({"slot_1": {"type": "move", "move_id": "moonblast", "target": 1}}, dec)


# --- v9: draft advisor ------------------------------------------------------
from collections import Counter as _Counter

from pokemon_agent import draft_llm
from pokemon_agent.game import DRAFT, Decision

CARD = {
    "fm": {"card_id": "fm", "species": "Flutter Mane", "ability": "Protosynthesis", "item": "Booster Energy",
           "moves": ["Moonblast", "Shadow Ball", "Icy Wind", "Protect"]},
    "ka": {"card_id": "ka", "species": "Kingambit", "ability": "Supreme Overlord", "item": "Black Glasses",
           "moves": ["Sucker Punch", "Iron Head", "Kowtow Cleave", "Protect"]},
    "in": {"card_id": "in", "species": "Incineroar", "ability": "Intimidate", "item": "Safety Goggles",
           "moves": ["Fake Out", "Knock Off", "Parting Shot", "Flare Blitz"]},
    "to": {"card_id": "to", "species": "Tornadus", "ability": "Prankster", "item": "Mental Herb",
           "moves": ["Bleakwind Storm", "Taunt", "Tailwind", "Protect"]},
}


def test_card_facts_roles_and_matchups():
    facts = draft_llm.card_facts(CARD["ka"], own=[CARD["in"]], foes=[CARD["fm"]])
    assert facts["threatened_by"] == [] and facts["strong_into"] == ["Flutter Mane"]
    assert draft_llm.roles(CARD["in"]) == ["Fake Out", "Intimidate", "pivot"]
    assert "speed control" in draft_llm.team_facts([CARD["in"], CARD["ka"]], [])["we_lack"]
    assert "speed control" not in draft_llm.team_facts([CARD["to"], CARD["ka"]], [])["we_lack"]
    early = draft_llm.team_facts([CARD["in"]], [], available=[CARD["to"], CARD["fm"], CARD["ka"]])
    assert "we_lack" not in early and early["role_supply"]["speed control"] == 2


class FakeDraft:
    def __init__(self, pick):
        self.pick, self.counts = pick, _Counter()

    def __call__(self, decision):
        return self.pick


def draft_decision():
    obs = {"cards": [CARD["ka"], CARD["in"], CARD["to"]], "picked": [], "opponent_picked": [{"card_id": "fm",
           "species": "Flutter Mane"}], "pick": 2}
    actions = [{"type": "draft_pick", "card_id": key} for key in ("ka", "in", "to")]
    return Decision(DRAFT, obs, actions, [], 14.0, None)


def advisor_with(reply, scores):
    inner = FakeDraft({"type": "draft_pick", "card_id": "ka"})
    service = FakeService(reply)
    advisor = draft_llm.DraftAdvisor(inner, service, "fast")
    advisor.candidates = lambda decision, chosen: [chosen, {"type": "draft_pick", "card_id": "in"},
                                                   {"type": "draft_pick", "card_id": "to"}]
    advisor.score = lambda decision, ranked, deadline: scores
    return advisor, service


def test_draft_llm_switches_only_among_near_ties():
    advisor, service = advisor_with('{"id":"1","reason":"Intimidate and Fake Out"}', [0.60, 0.59, 0.40])
    assert advisor(draft_decision())["card_id"] == "in"
    assert advisor.counts["llm_draft_changed"] == 1
    sent = json.loads(service.bodies[-1]["messages"][1]["content"])
    assert set(sent["candidates"]) == {"0", "1"}  # Tornadus is 0.20 below the model pick and is not offered


def test_draft_llm_keeps_model_pick_on_bad_reply_or_no_ties():
    advisor, _ = advisor_with("not json", [0.60, 0.59, 0.58])
    assert advisor(draft_decision())["card_id"] == "ka"
    advisor, service = advisor_with('{"id":"1"}', [0.60, 0.40, 0.30])
    assert advisor(draft_decision())["card_id"] == "ka" and not service.bodies


def test_draft_llm_is_stricter_on_early_picks():
    # Our first pick: 0.02 below the model pick is outside the early margin, so nothing is asked.
    advisor, service = advisor_with('{"id":"1"}', [0.60, 0.58, 0.40])
    assert advisor(draft_decision())["card_id"] == "ka" and not service.bodies


# --- v11: speed control situational option -----------------------------------
from pokemon_agent import guards
from pokemon_agent.guards import sets_speed, speed_move_wanted, speed_notes

TAILWIND_INFO = [{"moonblast": {"base_power": 95, "target": "normal", "category": "special"}},
                 {"tailwind": {"base_power": 0, "target": "allyside", "category": "status"},
                  "bleakwindstorm": {"base_power": 100, "target": "alladjacentfoes", "category": "special"}}]


def speed_board(foes, side=(), fields=()):
    return SimpleNamespace(observation={"active": [{"species": "sylveon"}, {"species": "tornadus"}],
                                        "opponents": [{"species": f} for f in foes],
                                        "side_conditions": list(side), "fields": list(fields)},
                           move_info=TAILWIND_INFO)


def test_tailwind_wanted_only_when_it_flips_speed():
    assert speed_move_wanted(speed_board(["rillaboom", "archaludon"])) == "tailwind"
    assert speed_move_wanted(speed_board(["rillaboom"], side=["tailwind"])) is None      # already up
    assert speed_move_wanted(speed_board(["kingambit", "amoonguss"])) is None            # we are already faster
    assert speed_move_wanted(speed_board(["rillaboom"], fields=["trickroom"])) is None   # Tailwind is backwards in TR
    notes = speed_notes({"slot_1": {"type": "move", "move_id": "tailwind", "target": 0}},
                        speed_board(["rillaboom", "archaludon"]))
    assert notes and "sylveon now outspeeds archaludon" in notes[0]


def test_speed_option_offered_only_with_switch(monkeypatch):
    dec = speed_board(["rillaboom", "archaludon"])
    attack = {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": "moonblast", "target": 1},
              "slot_1": {"type": "move", "move_id": "bleakwindstorm", "target": 0}}
    tail = {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": "moonblast", "target": 1},
            "slot_1": {"type": "move", "move_id": "tailwind", "target": 0}}
    dec.actions = [attack, tail]
    review = [([attack, tail], [0.55, 0.50])]
    tracker = guards.FieldTracker()
    monkeypatch.delenv("POKEMON_SPEED_ADVICE", raising=False)
    assert not guards.situational_options(review, attack, dec, tracker)
    monkeypatch.setenv("POKEMON_SPEED_ADVICE", "on")
    offered = guards.situational_options(review, attack, dec, tracker)
    assert [(a, reason) for a, _, reason in offered] == [(tail, "speed")] and sets_speed(tail, "tailwind")


def test_forced_speed_replaces_setter_slot_only(monkeypatch):
    dec = speed_board(["rillaboom", "archaludon"])
    dec.observation["active"] = [{"species": "sylveon", "hp": 1.0}, {"species": "tornadus", "hp": 0.9}]
    attack = {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": "moonblast", "target": 1},
              "slot_1": {"type": "move", "move_id": "bleakwindstorm", "target": 0}}
    tail = {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": "moonblast", "target": 1},
            "slot_1": {"type": "move", "move_id": "tailwind", "target": 0}}
    other = {"type": "doubles_turn", "slot_0": {"type": "move", "move_id": "moonblast", "target": 2},
             "slot_1": {"type": "move", "move_id": "tailwind", "target": 0}}
    dec.actions = [attack, other, tail]
    tracker = guards.FieldTracker()
    assert guards.forced_speed(attack, dec, tracker) == tail          # partner keeps its own target
    assert guards.forced_speed(tail, dec, tracker) is None            # already setting it
    dec.observation["active"][1]["hp"] = 0.2
    assert guards.forced_speed(attack, dec, tracker) is None          # setter too low to spend a turn
    monkeypatch.setenv("POKEMON_SPEED_ADVICE", "force")
    assert guards.speed_mode() == "force" and guards.speed_advice_enabled()


def test_no_trick_room_while_our_tailwind_is_up():
    dec = SimpleNamespace(observation={"active": [{"species": "ironhands"}, {"species": "porygon2"}],
                                       "opponents": [{"species": "sylveon"}, {"species": "rillaboom"}],
                                       "side_conditions": [], "fields": []},
                          move_info=[{"wildcharge": {"base_power": 90}}, {"trickroom": {"base_power": 0}}])
    assert speed_move_wanted(dec) == "trickroom"
    dec.observation["side_conditions"] = ["tailwind"]
    assert speed_move_wanted(dec) is None


def test_seed_targets_parse(monkeypatch):
    monkeypatch.delenv("POKEMON_SEEDS", raising=False)
    assert guards.seed_targets() is None
    monkeypatch.setenv("POKEMON_SEEDS", "3,6")
    assert guards.seed_targets() == (3, 6)
    monkeypatch.setenv("POKEMON_SEEDS", "4")
    assert guards.seed_targets() == (4, 4)
    monkeypatch.setenv("POKEMON_SEEDS", "99,0")
    assert guards.seed_targets() == (guards.SEEDS_MAX, 1)
    monkeypatch.setenv("POKEMON_SEEDS", "x")
    assert guards.seed_targets() is None


def test_more_seeds_keeps_originals_and_is_deterministic():
    base = [[1, 2, 3, 4], [5, 6, 7, 8]]
    grown = guards.more_seeds(base, 5)
    assert grown[:2] == base and len(grown) == 5 and grown == guards.more_seeds(base, 5)
    assert guards.more_seeds(base, 1) == base


def _recorder(calls, fail_when=None):
    def score(world, seat, actions, seeds, deadline, depth):
        calls.append((len(actions), len(seeds), depth))
        if fail_when is not None and len(seeds) >= fail_when:
            return None
        return [0.0] * len(actions)
    return score


def test_seed_scorer_unset_is_a_pure_passthrough(monkeypatch):
    from collections import Counter
    from time import perf_counter
    monkeypatch.delenv("POKEMON_SEEDS", raising=False)
    calls = []
    scorer = guards.SeedScorer(_recorder(calls), Counter())
    world = (0, ["r1", "r2"], [.5, .5])
    for _ in range(3):
        scorer(world, "p1", ["a", "b"], [[1, 2, 3, 4]] * 2, perf_counter() + 5, 2)
    assert calls == [(2, 2, 2)] * 3


def test_seed_scorer_expands_after_measuring(monkeypatch):
    from collections import Counter
    from time import perf_counter
    monkeypatch.setenv("POKEMON_SEEDS", "3,6")
    calls, counts = [], Counter()
    scorer = guards.SeedScorer(_recorder(calls), counts)
    world = (0, ["r1", "r2"], [.5, .5])
    two = [[1, 2, 3, 4], [5, 6, 7, 8]]
    scorer(world, "p1", ["a"] * 5, two, perf_counter() + 5, 2)       # first call only measures
    scorer(world, "p1", ["a"] * 5, two, perf_counter() + 5, 2)
    scorer(world, "p1", ["a"] * 9, [[1, 2, 3, 4]], perf_counter() + 5, 1)   # refine: measure
    scorer(world, "p1", ["a"] * 9, [[1, 2, 3, 4]], perf_counter() + 5, 1)
    scorer(world, "p1", ["a"] * 49, [[1, 2, 3, 4]], perf_counter() + 5, 1)  # wide screen: untouched
    scorer(world, "p1", ["a"] * 49, [[1, 2, 3, 4]], perf_counter() + 5, 1)
    assert [c[1] for c in calls] == [2, 6, 1, 3, 1, 1]
    assert counts["seeds_expanded"] == 2


def test_seed_scorer_respects_deadline_and_retries(monkeypatch):
    from collections import Counter
    from time import perf_counter
    monkeypatch.setenv("POKEMON_SEEDS", "3,6")
    calls, counts = [], Counter()
    scorer = guards.SeedScorer(_recorder(calls), counts)
    world = (0, ["r1"], [1.0])
    scorer.per_branch[2] = 10.0                                       # pretend branches are very slow
    scorer(world, "p1", ["a"] * 5, [[1, 2, 3, 4]] * 2, perf_counter() + 5, 2)
    assert calls[-1][1] == 2                                          # nothing fits: keep the shipped seeds
    calls.clear()
    failing = guards.SeedScorer(_recorder(calls, fail_when=3), counts)
    failing.per_branch[2] = 1e-6
    assert failing(world, "p1", ["a"] * 5, [[1, 2, 3, 4]] * 2, perf_counter() + 5, 2) == [0.0] * 5
    assert [c[1] for c in calls] == [6, 2] and counts["seeds_retry"] == 1
