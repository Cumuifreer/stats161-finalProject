import numpy as np

from pokemon_agent.research_policy.arena_vgc_discovery import discover
from pokemon_agent.research_policy.live_finalist_value_scale import measure


def test_arena_discovery_groups_active_versions_and_ignores_other_tables():
    def row(version, active, source=""):
        return (f'<tr data-active="{active}" class="provisional"><td>—</td><td>'
                f'<a href="/projects/sample/">Sample</a> <code>{version}</code>{source}</td>'
                '<td>1500</td><td>50%</td><td>3–2–1</td></tr>')

    source = '<a title="Source" href="https://github.com/example/sample">source</a>'
    html = ('<table class="standings-table">' + row("1", "true", source) + row("2", "true")
            + row("3", "false") + '</table><table class="matrix">' + row("4", "true") + '</table>')
    records = discover(html.encode("utf-8"), [{"project": "sample", "versions": ["1"]}])
    assert len(records) == 1 and records[0]["versions"] == ["1", "2"]
    assert records[0]["change"] == "versions_changed" and records[0]["repository"] == "example/sample"
    assert records[0]["entries"][0]["pair_results"] == "3–2–1"


def test_capacity_effect_keeps_untouched_games_in_denominator():
    rows = [
        {"pool": "first", "seat": "p1", "indices": [0, 10], "targets": np.array([[.5, .5]])},
        {"pool": "first", "seat": "p1", "indices": [0, 11], "targets": np.array([[-1., -1.]])},
    ]
    stats = measure(rows, ["first", "second"], np.array([[.5, .9], [.1, .8]]), .04)
    assert stats["changed_games_at_fixed_margin"] == 1
    assert stats["gated_effect_per_source_game"]["mean"] == .125
