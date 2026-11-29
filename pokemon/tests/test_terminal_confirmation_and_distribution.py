from collections import Counter
from time import perf_counter

import numpy as np
import torch

from pokemon_agent.research_policy import paired_terminal_distribution as distribution
from pokemon_agent.research_policy.live_finalist_public_redraw import propose
from pokemon_agent.research_policy.live_finalist_stability import StableTerminal, trials
from pokemon_agent.research_policy.pikapro_entities import EntityPolicy, INPUTS


WORLD = {"setup": {"seat": "p1", "events": ["public"], "lineups": [["own"], ["hypothesis"]]},
         "replies": ["reply1", "reply2"], "mass": [.75, .25]}


def test_selection_and_confirmation_partition_exact_original_seeds():
    seen = []

    class Worker:
        def call(self, _command, **data):
            seen.extend(data["trials"])
            return {"outcomes": [[[0., 0.], [1., 0.]]] * len(seen)}

    propose(Worker(), [WORLD], ["frozen", "alternative"], .10)
    first, second = trials([WORLD])
    assert first == seen[::2] and second == seen[1::2]
    assert not {tuple(row["seed"]) for row in first} & {tuple(row["seed"]) for row in second}


def test_losing_confirmation_vetoes_a_first_sample_nomination():
    calls = []

    class Pool:
        def run(self, setups, options, draw, deadline):
            calls.append(options)
            if len(calls) == 1:
                sample = [[0., 0.], [.5, 0.], [1., 0.]]
            else:
                sample = [[1., 0.], [.5, 0.]]
            return {"outcomes": [sample] * len(draw)}

    terminal = StableTerminal(Pool(), act=True)
    frame = {"options": ["frozen", "weaker", "best"], "scores": [[0., -.05, -.10]],
             "worlds": [WORLD], "turn": 1}
    metrics = Counter()
    assert terminal.review(frame, perf_counter() + 2., metrics) is None
    assert calls == [["frozen", "weaker", "best"], ["frozen", "best"]]
    assert metrics["terminal_disagreed"] == metrics["terminal_complete"] == 1
    assert not terminal.used


def test_swapping_actions_reverses_signed_outcome_distribution():
    torch.manual_seed(0)
    model = distribution.PairedDistribution(EntityPolicy(INPUTS, 1089, 32, 1)).eval()
    obs = torch.rand(2, INPUTS)
    moves = torch.tensor([[1, 11], [2, 18]])
    margins = torch.rand(2, 2, 2)
    with torch.inference_mode():
        direct = model.compare(obs, moves, margins)
        reverse = model.compare(obs, moves.flip(1), margins.flip(1))
    assert torch.allclose(direct, reverse.flip(-1), atol=1e-6)


def test_same_rollout_relative_outcomes_form_exact_histogram(monkeypatch):
    monkeypatch.setattr(distribution, "BASE_FRAME", lambda *args: {"valid": np.array([True, True, False])})
    row = {"values": [[[[0., 0.], [1., 0.]], [[1., 0.], [.5, 0.]]]], "weights": [1.]}
    target = distribution.paired_frame(row, "train", "p1")["histogram"]
    assert np.array_equal(target, [[0, .5, 0, 0, .5], [0, 0, 0, 0, 0]])
