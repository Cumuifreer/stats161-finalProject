from collections import Counter
from types import SimpleNamespace

import numpy as np

from pokemon_agent.research_policy.reply_leverage_data import joint_scores, label
from pokemon_agent.research_policy.reply_leverage_fit import summarize
from pokemon_agent.search import _key


def move(name):
    return {"slot_0": {"type": "move", "move_id": name, "target": 1}, "slot_1": {"type": "pass"}}


def test_both_reply_priors_use_the_same_short_payoffs():
    low, high, support = map(move, ("protect", "fakeout", "tailwind"))
    ours = [move("tackle"), move("thunderbolt")]

    def evaluate(command, **request):
        assert command == "evaluate"
        assert request["replies"] == [low, high, support]
        return {"matrix": [[[.5, .5], [.6, .6], [0., 0.]], [[.1, .1], [.2, .2], [.8, .8]]]}

    worker = SimpleNamespace(call=evaluate)
    counts = Counter()
    scores, overlap = joint_scores(SimpleNamespace(worker=worker, interaction=True), 0, "p1", ours,
                                  ([low, high], [.5, .5]), ([high, support], [.2, .8]), [[0], [1]], counts)
    assert np.argmax(scores, axis=1).tolist() == [0, 1]
    assert np.isclose(overlap, 1 / 3)
    assert counts["short_paths"] == 12


def test_observed_reply_must_map_after_our_options_are_selected():
    actual, unavailable = map(move, ("tailwind", "protect"))
    ours = [move("tackle"), move("thunderbolt")]
    world = {"request": {"seat": "p1", "events": ["|turn|1"], "lineups": [[], []]},
             "weight": .5, "legal": {_key(actual): actual}, "q_top": set(), "l_top": {_key(actual)}}

    def probe(command, **request):
        assert command == "probe" and request["options"] == ours
        assert all(row["reply"] == actual for row in request["trials"])
        assert len({tuple(row["seed"]) for row in request["trials"]}) == 4
        return {"pairs": 4, "outcomes": [0., .5, 1., -.5], "elapsed": [2.] * 4}

    counts = Counter()
    terminal = SimpleNamespace(call=probe)
    data = {"worlds": [world], "arms": ours, "turn": 1, "feature": [0.] * 10}
    config = {"reference_styles": [0, 3], "held_terminal_draws_per_group": 2}
    assert label(terminal, data, unavailable, 1, "x", config, "held", counts) is None
    result = label(terminal, data, actual, 1, "x", config, "held", counts)
    assert result["terminal_mean"] == .25
    assert counts["terminal_paths"] == 8
    assert counts["q_covers_observed"] == 0 and counts["l_covers_observed"] == 1


def test_estimate_includes_every_registered_source_game():
    estimate = summarize([{"root": 7, "terminal_mean": .8}, {"root": 7, "terminal_mean": -.2}],
                         [True, False], {7: "a", 8: "b"})
    assert estimate["all"]["source_games"] == 8 and estimate["all"]["gain"] == .1
    assert estimate["a"]["conditional_gain"] == .8 and estimate["b"]["conditional_gain"] is None
