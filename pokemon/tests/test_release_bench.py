import json

import pytest

from pokemon_agent.blind85 import used_pools


def test_archived_and_new_pool_fingerprints_are_both_excluded(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    history = data / "benchmark-pool-history.bin"
    historical = bytes(range(32))
    history.write_bytes(historical)
    latest = "f" * 64
    console = tmp_path / "captures/console/run/results"
    console.mkdir(parents=True)
    (console / "registration.json").write_text(json.dumps({"pools": {"1": latest}}), encoding="utf-8")

    assert used_pools([], tmp_path) == {historical.hex(), latest}
    history.write_bytes(historical[:-1])
    with pytest.raises(ValueError, match="Truncated benchmark pool history"):
        used_pools([], tmp_path)
