from collections import Counter

import pytest

from pokemon_agent.research_policy.paired_terminal_family_scale import panels


def test_family_diversity_retains_pool_count_and_allocates_equal_menus():
    rows = [(f"{source}-{pool}", source, menu) for source in ("a", "b")
            for pool in range(6) for menu in range(pool + 3)]
    assigned, samples = panels(rows, ["a", "b"], 41, 4, 12)
    assert assigned["mixed"] == {source: assigned[source][source][:2] for source in ("a", "b")}
    assert all(len(panel) == len(set(panel)) == 12 for panel in samples.values())
    assert all(len({pool for pool, _, _ in panel}) == 4 for panel in samples.values())
    assert Counter(source for _, source, _ in samples["mixed"]) == {"a": 6, "b": 6}


def test_family_diversity_rejects_an_unmatchable_budget():
    rows = [("a0", "a", 0), ("a1", "a", 0), ("b0", "b", 0), ("b1", "b", 0)]
    with pytest.raises(ValueError, match="matching menu budget"):
        panels(rows, ["a", "b"], 41, 2, 8)
