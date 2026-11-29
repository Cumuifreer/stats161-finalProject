from copy import deepcopy

import pytest
import torch

from pokemon_agent.game import BATTLE, Decision
from pokemon_agent.research_policy.pikapro_entities import INPUTS
from pokemon_agent.research_policy.real_terminal_pair_audit import audit_target
from pokemon_agent.research_policy.real_terminal_pair_train import SUPPORT, batch, policy_effect
from pokemon_agent.research_policy.real_terminal_pairs import MatchedTrace, Prefix, request_hash


def matching_games():
    target = {"round": 2, "turn": 1, "actions": [{"slot1": "protect"}, {"slot1": "switch"}],
              "indices": [10, 12], "search": [[0., -.08]], "obs": [0.] * INPUTS,
              "rank": 1, "eligible_alternates": 1, "propensity": 1.}
    target["menu"] = {key: target[key] for key in ("actions", "indices", "search")}
    views = {"p1": {"raw": {"private_own": 1}, "templates": []}, "p2": {"raw": {"private_own": 2}, "templates": []}}
    trace = [{"seat": seat, "round": 2, "turn": 1, "request_hash": request_hash(view),
              "action": target["actions"][0] if seat == "p1" else {"slot1": "attack"}}
             for seat, view in views.items()]
    source = {"actor": "p1", "winner": "p1", "target": target, "trace": trace, "counts": {s: {BATTLE: 1} for s in views}}
    control, alternate = deepcopy(source), deepcopy(source)
    alternate["trace"][0]["action"] = target["actions"][1]
    alternate["winner"] = "p2"
    return source, control, alternate, views


def test_one_legal_actor_action_changes_at_the_registered_simultaneous_request():
    source, control, alternate, views = matching_games()
    prefix = Prefix(source, alternate=True)
    for seat, view in views.items():
        prefix.check_request(2, seat, view)
    log = MatchedTrace()
    log.trace = alternate["trace"]
    prefix.verify(log)
    decision = Decision(BATTLE, {}, tuple(source["target"]["actions"]))
    assert prefix.action(2, "p1", decision, decision.actions[0]) == decision.actions[1]
    assert prefix.action(3, "p1", decision, decision.actions[0]) == decision.actions[0]
    assert audit_target(source, control, alternate)["gap"] == -1


def test_a_difference_in_rival_request_or_simultaneous_action_invalidates_pair():
    source, control, alternate, views = matching_games()
    prefix = Prefix(source, alternate=True)
    with pytest.raises(ValueError, match="recorded player request"):
        prefix.check_request(2, "p2", views["p1"])
    alternate["trace"][1]["action"] = {"slot1": "protect"}
    with pytest.raises(ValueError, match="opposing moves"):
        audit_target(source, control, alternate)


def test_logged_choice_evaluation_weights_only_supported_full_menu_nominations():
    menu = {"indices": [0, 1, 2], "search": [[0., -.1, -.15]]}
    template = {"menu": menu, "obs": [0.] * INPUTS, "gap": .5, "propensity": .5}
    rows = [template | {"pool": "a", "rank": 2}, template | {"pool": "a", "rank": 1}]
    viewed = batch(rows, "cpu")
    probs = torch.zeros((2, 2, 4, len(SUPPORT)))
    probs[:, 0, :, SUPPORT.index(.5)] = 1.
    probs[:, 1, :, SUPPORT.index(0.)] = 1.
    gains, stats = policy_effect(probs, viewed, rows, ["a", "b"], torch.tensor(SUPPORT))
    assert stats["full_menu_nominations"] == 2
    assert stats["logged_nominations"] == 1
    assert gains == {"a": .5, "b": 0.}
