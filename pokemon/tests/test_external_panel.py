from pokemon_agent.game import DECISION_LIMIT
from pokemon_agent.research_ai85.providers import FLASH, JEV
from pokemon_agent.research_policy import external_panel as panel


def game(actor, won, api=()):
    return {"actor": actor, "winner": actor if won else {"p1": "p2", "p2": "p1"}[actor],
            "first": "p1", "last_turn": 3, "first_observed_faint": None,
            "counts": {"p1": {}, "p2": {}},
            "clocks": {seat: {phase: [1.] for phase in DECISION_LIMIT} for seat in ("p1", "p2")},
            "opponent_fallbacks": 0, "opponent_api": list(api)}


def result(frozen, assisted, api=()):
    return {"arms": {arm: [game(seat, win, api) for seat, win in zip(("p1", "p2"), wins, strict=True)]
                     for arm, wins in zip(panel.ARMS, (frozen, assisted), strict=True)}}


def test_ace_variants_do_not_double_weight_their_lineage():
    # Ace+Flash and Pivot share a lineage. Keep the designated first representative.
    names = [panel.ACE, "pivot-pressure", panel.QUICKSILVER]
    rows = {
        (panel.ACE, 10): result((True, True), (True, False)),
        ("pivot-pressure", 10): result((True, True), (True, True)),
        (panel.QUICKSILVER, 10): result((False, False), (True, False)),
    }
    measured = panel.report(names, [10], rows)
    assert measured["primary_per_family"] == [panel.ACE, panel.QUICKSILVER]
    assert measured["family_macro_rates"] == [.5, .5]
    assert measured["family_macro_paired_delta_ci95"] == [0., 0.]


def test_paid_opponent_requires_applied_decisions_and_logs_the_returned_usage():
    responded = {"model_requested": FLASH, "outcome": "response", "phase": "moving", "seconds": .6,
                 "accepted": True, "changed": True, "input_miss": 15, "output": 3, "peak_usd": .000008}
    unplayed = {"model_requested": JEV, "outcome": "response", "phase": "team_preview", "seconds": .2,
                "eligible": False}
    records = [game("p1", True, [responded, unplayed]), game("p2", True)]
    assert panel.api_stats(records, "opponent_api", FLASH)["games_with_accepted_decision"] == 1
    assert panel.api_stats(records, "opponent_api", FLASH)["tokens"]["input_miss"] == 15
    assert panel.api_stats(records, "opponent_api", JEV)["games_with_accepted_decision"] == 0
    assert panel.api_stats(records, "opponent_api", JEV)["responses"] == 1
