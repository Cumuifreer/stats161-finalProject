import asyncio
import json
import os
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest

pytest.importorskip("textual")
pytest.importorskip("psutil")

from textual.widgets import Button, Input, RichLog, Select, Static, TabbedContent

from pokemon_agent.console_jobs import (
    ABRA, ALPHAMON, CHAMPIONS_FAST, CHAMPIONS_SEARCH, JEV_POKE, QUICKSILVER_JEV, QUICKSILVER_JEV_LABEL, RELEASE_LABEL,
    Telemetry, benchmark_args, testing_args as worker_args,
)
from pokemon_agent.blind85 import used_pools
from pokemon_agent.testing_console import PokemonConsole
from pokemon_agent.testing_live import _testing


def test_testing_worker_args_and_assignment():
    assert worker_args("flash", "match-test_3")[-2:] == ["--match-id", "match-test_3"]
    with pytest.raises(ValueError):
        worker_args("flash", "--tournament x")
    matching = dict(context="testing", game_type="pokemon_vgc_doubles_draft", match_id="x", tournament_id=None)
    assert _testing(SimpleNamespace(**matching))
    assert not _testing(SimpleNamespace(**(matching | {"tournament_id": "real-event"})))
    assert not _testing(SimpleNamespace(**(matching | {"game_type": "other"})))


def test_console_registrations_are_excluded_from_fresh_pools(tmp_path):
    results = tmp_path / "captures" / "console" / "run-123" / "results"
    results.mkdir(parents=True)
    (results / "registration.json").write_text(json.dumps({"pools": {"123": "a" * 64}}), encoding="utf-8")
    (results / "manifest.json").write_text(json.dumps({"pools": {"456": "b" * 64}}), encoding="utf-8")
    assert used_pools([], tmp_path) == {"a" * 64, "b" * 64}


def test_console_wires_alpha_with_a_portable_preset(tmp_path):
    fixtures = tmp_path / "fixtures"
    alpha = fixtures / "alphamon-91ca575-review"
    other = (fixtures / "strength-ace-b74574a/agent/agent.py",
             fixtures / "quicksilver-hok-public/pokemon/sim/node_modules/@pkmn/sim/package.json")
    alpha.mkdir(parents=True)
    for file in other:
        file.parent.mkdir(parents=True)
        file.touch()
    from pokemon_agent.research_policy.alphamon_opponent import DEX_FILES

    for name in ("release-era-source.zip", "alphamon_finetuned__best.pt", *DEX_FILES.values()):
        (alpha / name).touch()
    args = benchmark_args("champion", ALPHAMON, 4, 87201011, tmp_path / "job", tmp_path, fixtures)
    assert args[:2] == ["-m", "pokemon_agent.research_policy.external_matches"]
    got = {key: args[args.index(key) + 1] for key in (
        "--opponent", "--source", "--alpha-device", "--alpha-rollouts", "--alpha-tokens", "--workers",
    )}
    assert got == {"--opponent": ALPHAMON, "--source": str(alpha), "--alpha-device": "cpu",
                   "--alpha-rollouts": "16", "--alpha-tokens": "32", "--workers": "1"}


@pytest.mark.parametrize("opponent", (CHAMPIONS_FAST, CHAMPIONS_SEARCH))
def test_console_wires_both_champions_lab_modes_to_the_reviewed_runtime(tmp_path, opponent):
    fixtures = tmp_path / "fixtures"
    source = fixtures / "champions-lab-09d5998-review"
    runtime = tmp_path / "runtime-champions-lab-09d5998"
    for path in (fixtures / "strength-ace-b74574a/agent/agent.py",
                 fixtures / "quicksilver-hok-public/pokemon/sim/node_modules/@pkmn/sim/package.json",
                 source / "LICENSE", source / "calc-0.12.0.tgz", source / "src/engine/policy/search.ts"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    with pytest.raises(ValueError, match="calc"):
        benchmark_args("champion", opponent, 2, 11, tmp_path / "job", tmp_path, fixtures)
    artifact = runtime / "calc/dist/index.js"
    artifact.parent.mkdir(parents=True)
    artifact.touch()
    args = benchmark_args("champion", opponent, 2, 11, tmp_path / "job", tmp_path, fixtures)
    assert args[:2] == ["-m", "pokemon_agent.research_policy.external_matches"]
    assert {key: args[args.index(key) + 1] for key in ("--opponent", "--source", "--runtime")} == {
        "--opponent": opponent, "--source": str(source), "--runtime": str(runtime),
    }


@pytest.mark.skipif(os.name != "nt", reason="The native Preview CUDA preset uses the reviewed Windows wheel")
def test_console_native_preview_runs_the_audited_abra_comparison(tmp_path):
    fixtures = tmp_path / "fixtures"
    source = fixtures / "pikapro-0.2.0-review"
    runtime = tmp_path / "runtime-pikapro-0.2.0"
    abra = fixtures / "abra-cc54b90-review"
    parser = fixtures / "vgc-bench-d79f953-review"
    parser_runtime = tmp_path / "runtime-vgc-parser"
    for path in (fixtures / "strength-ace-b74574a/agent/agent.py",
                 fixtures / "quicksilver-hok-public/pokemon/sim/node_modules/@pkmn/sim/package.json",
                 source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl", runtime / "pikapro/_pikapro.pyd",
                 abra / "solver/mag/model/mag-v1.json", abra / "solver/mag/model/doduo-v1.json",
                 abra / "solver/prior/model/freq-v0.json", parser / "poke-env-379a046-source.zip",
                 parser_runtime / "manifest.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / "archive/registry").mkdir(parents=True)
    args = benchmark_args("native-preview", ABRA, 1, 89030600, tmp_path / "job", tmp_path, fixtures)
    assert args[:3] == ["-m", "pokemon_agent.research_policy.reply_guard_fixed_setup", "--native-preview"]
    assert "--lineup-net" not in args
    expected = {"--source": str(source), "--runtime": str(runtime), "--abra-source": str(abra),
                "--parser-source": str(parser), "--parser-runtime": str(parser_runtime),
                "--native-preview-backend": "batch", "--native-preview-device": "cuda", "--opponents": ABRA,
                "--prior-workspace": str(tmp_path / "archive/registry")}
    assert {name: args[args.index(name) + 1] for name in expected} == expected
    with pytest.raises(ValueError, match="external research opponent"):
        benchmark_args("native-preview", JEV_POKE, 2, 89030600, tmp_path / "job", tmp_path, fixtures)


def test_usage_poll_reads_partial_lines_once(tmp_path):
    row = dict(model_requested="deepseek-v4-pro", utc="2026-11-27T06:04:00+00:00",
               input_hit=400, input_miss=1200, output=70, outcome="response")
    data = json.dumps(row)
    usage = tmp_path / "api-usage.jsonl"
    usage.write_text(data + "\n" + data[:10], "utf8")
    telemetry = Telemetry()
    telemetry.poll(tmp_path)
    assert telemetry.providers[row["model_requested"]]["attempts"] == 1
    with usage.open("a", encoding="utf8") as stream:
        stream.write(data[10:] + "\n")
    telemetry.poll(tmp_path)
    telemetry.poll(tmp_path)
    count = telemetry.providers[row["model_requested"]]
    assert count["attempts"] == count["metered"] == 2
    assert count["estimated"] == pytest.approx(2 * (.044*400 + 1.32*1200 + 3.96*70) / 1e6)


def test_finished_benchmark_surfaces_pair_count_and_interval(tmp_path):
    folder = tmp_path / "results"
    folder.mkdir()
    (folder / "matches.json").write_text(json.dumps({"report": {"scout": {"rival": {
        "wins": 4, "games": 4, "paired_bootstrap_95": [1, 1], "exact_cluster_95": [.16, 1],
    }}}}), "utf8")
    assert Telemetry().finish_benchmark(tmp_path) == [("scout · rival", 4, 4, [.16, 1], "exact cluster")]

    local = tmp_path / "local"
    local.mkdir()
    (local / "run.log").write_text("Earlier output\n" + json.dumps({
        "completed_pairs": 2, "agents": [{"wins": 3, "win_rate_ci95": [.5, 1]}, {"wins": 1}],
        "paired_scores": {"1": [1, 1], "2": [0, 1]},
    }, indent=2), "utf8")
    label, wins, count, interval, method = Telemetry().finish_benchmark(local)[0]
    assert (label, wins, count, method) == ("", 3, 4, "exact cluster")
    assert interval == pytest.approx([.01258, 1], rel=1e-4)


@pytest.mark.parametrize("batch_usage", [True, False])
def test_live_benchmark_counts_completed_records_once(tmp_path, batch_usage):
    batches = tmp_path / "results" / "batches"
    batches.mkdir(parents=True)
    batch = batches / "42.json"
    batch.write_text('{"games": [', "utf8")
    telemetry = Telemetry(batch_usage=batch_usage)
    telemetry.poll(tmp_path)
    assert not telemetry.completed_games
    call = {"model_requested": "jev-1.14.0", "outcome": "response"}
    batch.write_text(json.dumps({"games": [{"actor": "p1", "winner": "p2", "candidate_api": [call]},
                                            {"actor": "p2", "winner": "p2"}]}), "utf8")
    if not batch_usage:
        (tmp_path / "api-usage.jsonl").write_text(json.dumps(call) + "\n", "utf8")
    telemetry.poll(tmp_path)
    telemetry.poll(tmp_path)
    assert telemetry.completed_games == 2
    assert telemetry.providers["jev-1.14.0"]["attempts"] == 1


def test_console_starts_and_stops_existing_testing_worker(tmp_path, monkeypatch):
    pytest.importorskip("dotenv")
    monkeypatch.setenv("ALTRUAGENT_OFFICIAL_AGENT_KEY", "local-test-fixture")
    monkeypatch.setenv("TYPESAFE_API_KEY", "local-jev-fixture")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "local-flash-fixture")
    args = []

    class Run:
        process = SimpleNamespace(poll=lambda: None, returncode=None)
        phase = "Running"
        model = "Loaded"
        label = "Test"
        telemetry = Telemetry()
        log = Queue()
        reader = None
        stopper = None

        def __init__(self, folder):
            self.folder = folder

        def stop(self):
            self.process = SimpleNamespace(poll=lambda: 0, returncode=0)

    def launch(project, folder, arguments, environment, label):
        args.extend(arguments)
        return Run(folder)

    async def check():
        app = PokemonConsole(tmp_path, tmp_path / ".env", launcher=launch)
        async with app.run_test(size=(112, 42)) as pilot:
            assert not list(app.query(Select))
            assert RELEASE_LABEL in str(app.query_one("#testing-agent", Static).render())
            app.query_one("#match-id", Input).value = "example"
            await pilot.pause()
            assert await pilot.click("#testing-start")
            await pilot.pause()
            assert app.runs["testing"].process.poll() is None
            app.query_one("TabbedContent").active = "testing-tab"
            await pilot.pause()
            assert await pilot.click("#testing-stop")
            await pilot.pause()
            assert app.runs["testing"].process.poll() == 0

    asyncio.run(check())
    assert args == ["-m", "pokemon_agent.console_worker", "--variant", "full", "--match-id", "example"]
    assert "bench" in benchmark_args("joint", "tactical", 1, 1, tmp_path, tmp_path, tmp_path)


def test_jev_poke_research_command_preserves_request_limits(tmp_path):
    fixtures = tmp_path / "fixtures"
    source = fixtures / "jev-poke-9dd680a-review" / "jev-poke-source.zip"
    for file in (source, tmp_path / "runtime-jev-poke-9dd680a" / "manifest.json",
                 fixtures / "strength-ace-b74574a" / "agent/agent.py",
                 fixtures / "quicksilver-hok-public" / "pokemon/sim/node_modules/@pkmn/sim/package.json"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    with pytest.raises(ValueError, match="2–3 paired pools"):
        benchmark_args("champion", JEV_POKE, 4, 1, tmp_path, tmp_path, fixtures)

    arguments = benchmark_args("champion", JEV_POKE, 2, 1, tmp_path, tmp_path, fixtures)
    assert arguments[:2] == ["-m", "pokemon_agent.research_policy.external_matches"]
    assert Path(arguments[arguments.index("--source") + 1]) == source
    assert arguments[arguments.index("--jev-attempts-per-match") + 1] == "8"
    assert arguments[arguments.index("--pairs") + 1] == "2"


def test_console_full_release_benchmark_uses_bundled_opponent_and_both_keys(tmp_path, monkeypatch):
    for key in ("TYPESAFE_API_KEY", "DEEPSEEK_API_KEY", "ALTRUAGENT_OFFICIAL_AGENT_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("pokemon_agent.testing_console.shutil.which", lambda *args, **kwargs: "node")
    env_file = tmp_path / ".env"
    env_file.write_text("TYPESAFE_API_KEY=jev-fixture\nALTRUAGENT_OFFICIAL_AGENT_KEY=official-fixture\n", "utf8")
    recorded = []

    def launch(project, folder, arguments, environment, label):
        recorded.append((arguments, environment, label))
        results = folder / "results"
        results.mkdir(parents=True)
        (results / "matches.json").write_text(json.dumps({"report": {QUICKSILVER_JEV: {
            "wins": 68, "games": 96, "paired_bootstrap_95": [.6, .8],
            "candidate_clocks": {"draft": {"p95_ms": 3180}, "team_preview": {"p95_ms": 34590},
                                 "moving": {"p95_ms": 4210}},
            "candidate_events": {"draft_timeout": 1},
            "opponent_events": {"moving_timeout": 2, "bank_forfeit": 1},
        }}}), encoding="utf-8")
        log = Queue()
        log.put("Benchmark worker detail")
        return SimpleNamespace(process=SimpleNamespace(poll=lambda: 0, returncode=0), folder=folder,
                               label=label, telemetry=Telemetry(), log=log, reader=None, stopper=None, model=None)

    async def check():
        app = PokemonConsole(tmp_path, env_file, launcher=launch)
        notices = []
        monkeypatch.setattr(app, "notify", lambda message, **kwargs: notices.append(message))
        async with app.run_test(size=(112, 42)) as pilot:
            tabs = app.query_one(TabbedContent)
            tabs.active = "bench-tab"
            await pilot.pause()
            assert not list(app.query(Select))
            matchup = str(app.query_one("#bench-matchup", Static).render())
            assert RELEASE_LABEL in matchup and QUICKSILVER_JEV_LABEL in matchup
            app.query_one("#pairs", Input).value = "48"
            app.query_one("#seed", Input).value = "123456"
            assert await pilot.click("#bench-start")
            await pilot.pause()
            assert notices == ["DeepSeek API key is missing"]
            assert not recorded
            with env_file.open("a", encoding="utf8") as stream:
                stream.write("DEEPSEEK_API_KEY=flash-fixture\n")
            await pilot.pause(0.35)
            assert await pilot.click("#bench-start")
            await pilot.pause()
            assert len(recorded) == 1, notices
            assert tabs.active == "log-tab"
            assert any("Benchmark worker detail" in line.text for line in app.query_one(RichLog).lines)
            status = str(app.query_one("#status", Static).render())
            for detail in ("68/96 wins", "Draft 3.18s", "Preview 34.59s", "Battle 4.21s", "Timeouts 3", "Bank forfeits 1"):
                assert detail in status

    asyncio.run(check())
    [(arguments, environment, label)] = recorded
    assert arguments[:-1] == ["-m", "pokemon_agent.release_bench", "--seed", "123456", "--pairs", "48", "--output"]
    assert Path(arguments[-1]).name == "results"
    assert label == RELEASE_LABEL
    assert environment["TYPESAFE_API_KEY"] == "jev-fixture"
    assert environment["DEEPSEEK_API_KEY"] == "flash-fixture"
    assert "ALTRUAGENT_OFFICIAL_AGENT_KEY" not in environment


def test_console_tournament_requires_confirmation_and_stops_its_runner(tmp_path, monkeypatch):
    monkeypatch.setenv("ALTRUAGENT_OFFICIAL_AGENT_KEY", "local-official")
    monkeypatch.setenv("TYPESAFE_API_KEY", "local-jev")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "local-flash")
    launches = []
    stops = []

    def launch(project, folder, arguments, environment, label):
        launches.append(arguments)
        log = Queue()
        log.put('{"console":"tournament","state":"Waiting for Pokémon Tournament"}')
        process = SimpleNamespace(poll=lambda: process.returncode, returncode=None)
        run = SimpleNamespace(process=process, folder=folder, phase="Starting", model="Waiting for worker",
                              label=label, telemetry=Telemetry(), log=log, reader=None, stopper=None)

        def stop():
            stops.append(arguments)
            process.returncode = 0
        run.stop = stop
        return run

    async def check():
        app = PokemonConsole(tmp_path, tmp_path / ".env", launcher=launch)
        async with app.run_test(size=(80, 24)) as pilot:
            tabs = app.query_one(TabbedContent)
            assert tabs.active == "testing-tab" and not launches
            tabs.active = "tournament-tab"
            await pilot.pause()
            assert not launches
            assert await pilot.click("#tournament-start")
            await pilot.pause()
            assert not launches
            assert app.screen.focused.id == "cancel-tournament"
            await pilot.press("escape")
            await pilot.pause(0.35)
            assert not launches
            assert await pilot.click("#tournament-start")
            await pilot.pause()
            assert await pilot.click("#confirm-tournament")
            await pilot.pause()
            assert launches == [["-m", "pokemon_agent.console_worker", "--tournament"]]
            assert tabs.active == "log-tab"
            assert "Waiting for Pokémon Tournament" in str(app.query_one("#status", Static).render())
            assert app.query_one("#testing-start", Button).disabled
            tabs.active = "tournament-tab"
            await pilot.pause()
            assert await pilot.click("#tournament-stop")
            await pilot.pause()
            assert stops == launches and app.runs["tournament"].process.poll() == 0

    asyncio.run(check())
