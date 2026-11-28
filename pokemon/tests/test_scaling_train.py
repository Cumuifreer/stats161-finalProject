import sys

import numpy as np

from pokemon_agent.research_policy import scaling_train
from pokemon_agent.research_policy.scaling_train import subset


def test_scaling_subset_keeps_entire_pools_and_nests_fractions():
    episodes = np.arange(32)
    quarter, first = subset(episodes, .25, 81)
    half, second = subset(episodes, .50, 81)
    assert set(first).issubset(second)
    assert len(first) == 2 and len(second) == 4
    assert quarter.sum() == 8 and half.sum() == 16
    assert np.array_equal(episodes[quarter] // 4, np.repeat(first, 4))


def test_scaling_wrapper_preserves_training_data_argument(monkeypatch, tmp_path):
    output = tmp_path / "model"
    observed = []
    monkeypatch.setattr(sys, "argv", ["scaling_train", "--data", "published-replay",
                                     "--output", str(output), "--data-fraction", "0.25"])
    monkeypatch.setattr(scaling_train.train, "main", lambda: observed.extend(sys.argv[1:]))
    monkeypatch.setattr(scaling_train, "save", lambda *_: None)
    scaling_train.run()
    assert observed == ["--data", "published-replay", "--output", str(output)]
