from collections import Counter
from time import perf_counter
from types import SimpleNamespace

import torch

from pokemon_agent.research_policy.joint_reply_net import JointReplyNetwork
from pokemon_agent.research_policy.reply_public_fit import choice_likelihood, coverage, widen
from pokemon_agent.research_policy import reply_public_runtime
from pokemon_agent.search import _key


def test_reply_likelihood_marginalizes_hypotheses_with_missing_targets():
    probabilities = torch.tensor([[.75, .25], [.3, .7], [.2, .8], [.2, .8]])
    batch = {"target": torch.tensor([1, -1, 0, 0]), "weight": torch.tensor([[.4, .6], [1., 0.]]),
             "counts": torch.tensor([2, 2, 2, 2])}
    values = choice_likelihood(probabilities, batch, smoothing=.10)
    torch.testing.assert_close(values, torch.tensor([(.9 * .25 + .05) * .4, .9 * .2 + .05]))


def test_reply_coverage_does_not_credit_unavailable_or_padded_hypotheses():
    batch = {"target": torch.tensor([2, -1, 1, 1]), "weight": torch.tensor([[.4, .6], [1., 0.]])}
    menus = torch.tensor([[0, 1, -1], [0, 2, -1], [0, 2, -1], [1, 2, -1]])
    assert coverage(menus, batch, 3).tolist() == [False, False]
    menus[0, 1] = 2
    assert coverage(menus, batch, 3).tolist() == [True, False]


def test_widening_preserves_reply_logits_and_breaks_gradient_symmetry():
    torch.manual_seed(2)
    config = {"state_size": 5, "action_size": 7, "width": 8, "action_width": 6, "tail_head": True}
    network = JointReplyNetwork(**config)
    large, architecture = widen(network, config, 2, 42, .02)
    state, actions = torch.randn(3, 5), torch.randn(3, 11, 7)
    assert architecture["width"] == 16
    torch.testing.assert_close(large(state, actions), network(state, actions), atol=2e-6, rtol=0.)
    large(state, actions).sum().backward()
    gradient = large.context[5].weight.grad
    assert not torch.equal(gradient[:8], gradient[8:])


def test_calibrated_search_preserves_width_posterior_and_same_compute_shadow(monkeypatch):
    possible = [{"slot_0": {"type": "switch", "species": name}, "slot_1": {"type": "pass"}}
                for name in ("ironhands", "arcanine")]
    enemy = SimpleNamespace(actions=possible)
    priors = {"neutral": {_key(possible[0]): .51, _key(possible[1]): .49}}
    proxy = SimpleNamespace(forecast=lambda *args: {})

    def frozen(*args):
        proxy.forecast(enemy, "p2", {}, {}, [], args[-1])
        return (0, [possible[0]], [1.]), priors

    battle = SimpleNamespace(profiles={}, proxy=proxy, _world=frozen, _expert_weights=lambda defaults: {"neutral": 1.})
    review = SimpleNamespace(window=5, share=.2, probabilities=lambda features: [.10, .90])
    monkeypatch.setattr(reply_public_runtime, "BattleEncoder",
                        lambda profiles: SimpleNamespace(encode=lambda *args, **kwargs: SimpleNamespace(action_indices=[0, 1])))
    counts = Counter()
    decision = SimpleNamespace(observation={"turn": 1})
    for active in (False, True):
        with reply_public_runtime.attach(battle, review, counts, act=active):
            after, unchanged = battle._world(decision, "p1", "p2", {"events": []}, {"p1": []},
                                             ("assumed",), 0, set(), perf_counter() + 5.)
            assert after == (0, [possible[int(active)]], [1.])
            assert unchanged is priors
    assert counts["supported"] == counts["would_change_reply_set"] == 2
    assert counts["applied_distribution"] == 1
