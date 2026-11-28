import asyncio
import json

from pokemon_agent.console_study import StudyProgress
from pokemon_agent.testing_console import PokemonConsole
from textual.widgets import DataTable, TabbedContent


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def registered(root):
    write(root / "design.json", {"arms": ["frozen", "experimental"], "groups": {"opponent": {"seed": 10, "pairs": 2}}})
    batches = root / "opponent" / "batches"
    batches.mkdir(parents=True)
    return batches


def pair():
    return {"frozen": [{"actor": "p1", "winner": "p1"}, {"actor": "p2", "winner": "p2"}],
            "experimental": [{"actor": "p1", "winner": "p1"}, {"actor": "p2", "winner": "p1"}]}


def test_study_only_counts_complete_registered_pool_blocks_and_retries_partial_writes(tmp_path):
    batches = registered(tmp_path)
    write(batches / "9.json", pair())
    (batches / "10.json").write_text("{", encoding="utf-8")
    study = StudyProgress(tmp_path)
    assert study.rows() == (("opponent", "0/8", "Awaiting batches", "—", "—"),)
    write(batches / "10.json", pair())
    assert study.rows() == (("opponent", "4/8", "Partial results", "2/2", "1/2"),)
    write(batches / "11.json", pair())
    matches = batches.parent / "matches.json"
    matches.write_text("{", encoding="utf-8")
    assert study.rows() == (("opponent", "8/8", "Partial results", "4/4", "2/4"),)
    write(matches, {"pools": {"10": "one", "11": "two"}, "records": {name: {} for name in pair()}})
    assert study.rows() == (("opponent", "8/8", "Results saved", "4/4", "2/4"),)


def test_study_tab_observes_existing_files_without_launching_a_process(tmp_path):
    batches = registered(tmp_path)
    write(batches / "10.json", pair())

    async def scenario():
        app = PokemonConsole(tmp_path, tmp_path / ".env", tmp_path / "fixtures", study=StudyProgress(tmp_path))
        async with app.run_test() as pilot:
            app.query_one(TabbedContent).active = "study-tab"
            await pilot.pause()
            table = app.query_one("#study-results", DataTable)
            assert table.get_row_at(0) == ["opponent", "4/8", "Partial results", "2/2", "1/2"]
            write(batches / "11.json", pair())
            app.refresh_study()
            assert table.get_row_at(0)[1] == "8/8"
            assert not app.runs

    asyncio.run(scenario())
