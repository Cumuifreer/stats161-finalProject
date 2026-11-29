from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
from zipfile import ZipFile

import pytest

from pokemon_agent.research_policy import native_preview_recover
from pokemon_agent.research_policy.native_preview_report import forecast_coverage
from pokemon_agent.research_policy.native_preview_search import lineup_order, opponent_worlds, select_menu


def test_native_preview_menu_preserves_physical_leads_and_anchor():
    positions = {name: i for i, name in enumerate("abcdef")}
    actions = {}
    for leads in permutations(positions, 2):
        for back in combinations([name for name in positions if name not in leads], 2):
            action = {"type": "select_lineup", "leads": list(leads), "bring": [*back[::-1], *leads[::-1]]}
            actions[lineup_order(action, positions)] = action
    anchor = actions[(1, 0, 4, 5)]
    nominated = (0, 1, 2, 3)
    menu = select_menu(anchor, list(actions), nominated, actions, lambda a: lineup_order(a, positions))
    assert len(menu) == 10
    assert list(menu.values())[0] is anchor
    assert list(menu.values())[1] is actions[nominated]
    assert len({choice[:2] for choice in menu}) >= 6
    assert all(choice[-2] < choice[-1] for choice in menu)


def test_forecast_coverage_distinguishes_ordered_leads_and_unique_quartets():
    def action(quartet, leads):
        return {"bring": list(quartet), "leads": list(leads)}

    forecast = [(action(quartet, leads), 1) for quartet, leads in (
        ("abcd", "ab"), ("abcd", "ba"), ("abce", "ab"), ("abcf", "ac"), ("abde", "ad"), ("abdf", "ad"),
    )]
    same_four = forecast_coverage(forecast, action("dcba", "ba"))
    assert same_four["forecast_top4_bring_hits"] == 1
    assert same_four["forecast_top4_ordered_hits"] == 0
    assert same_four["forecast_any_ordered_hits"] == 1
    assert forecast_coverage(forecast, action("abdf", "ad"))["forecast_top4_bring_hits"] == 0


def test_six_worlds_keep_the_same_primary_cases_and_add_two_distinct_orders():
    entries = [(dict(bring=list(bring), leads=list(leads)), 1) for bring, leads in (
        ("abcd", "ab"), ("dcba", "ab"), ("abcd", "ba"), ("abce", "ac"),
        ("bcef", "ef"), ("bdef", "bd"), ("abce", "ca"), ("acde", "ad"),
    )]
    primary, extra = opponent_worlds(entries, 6)
    assert (primary, []) == opponent_worlds(entries, 4)
    assert primary == [entries[i][0] for i in (0, 3, 4, 5)]
    assert extra == [entries[i][0] for i in (2, 6)]


def test_development_recovery_requires_exact_archive_and_no_console_imports(tmp_path, monkeypatch):
    package = tmp_path / "pokemon_agent"
    package.mkdir()
    monkeypatch.setattr(native_preview_recover, "LAB_DIRECTORY", package)
    archive = tmp_path / "prior.zip"
    saved = b"PREVIOUS = True\n"
    hashes = {str(package / f"{name}.py"): sha256(saved).hexdigest()
              for name in native_preview_recover.UI_MODULES}
    with ZipFile(archive, "w") as saved_sources:
        for file in hashes:
            saved_sources.writestr(f"pokemon_agent/{Path(file).name}", saved)
    registered = {"files": hashes, "policy": "frozen"}
    changed = {"files": dict.fromkeys(hashes, "changed"), "policy": "frozen"}
    source = package / "simulation.py"
    source.write_text("pass\n", encoding="utf8")
    assert set(native_preview_recover.verify_snapshot(changed, registered, archive, package)) == hashes.keys()
    with pytest.raises(RuntimeError, match="policy, model, settings or runtime"):
        native_preview_recover.verify_snapshot(changed | {"policy": "other"}, registered, archive, package)
    source.write_text("from . import console_jobs\n", encoding="utf8")
    with pytest.raises(RuntimeError, match="imports the changed TUI"):
        native_preview_recover.verify_snapshot(changed, registered, archive, package)
