import asyncio
import json
import os
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest

pytest.importorskip("textual")
pytest.importorskip("psutil")

from textual.widgets import Input, Select

from pokemon_agent.console_jobs import (
    ABRA, ALPHAMON, CHAMPIONS_FAST, CHAMPIONS_SEARCH, JEV_POKE, Telemetry, benchmark_args, testing_args as worker_args,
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


def test_live_benchmark_counts_completed_records_once(tmp_path):
    batches = tmp_path / "results" / "batches"
    batches.mkdir(parents=True)
    batch = batches / "42.json"
    batch.write_text('{"games": [', "utf8")
    telemetry = Telemetry()
    telemetry.poll(tmp_path)
    assert not telemetry.completed_games
    batch.write_text(json.dumps({"games": [{"actor": "p1", "winner": "p2"},
                                            {"actor": "p2", "winner": "p2"}]}), "utf8")
    telemetry.poll(tmp_path)
    telemetry.poll(tmp_path)
    assert telemetry.completed_games == 2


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
        app = PokemonConsole(tmp_path, tmp_path / ".env", tmp_path, launcher=launch)
        async with app.run_test(size=(112, 42)) as pilot:
            assert app.query_one("#testing-version", Select).value == "full"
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


def test_console_jev_poke_benchmark_bounds_and_credentials(tmp_path, monkeypatch):
    pytest.importorskip("dotenv")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unrelated-local-test-key")
    monkeypatch.setattr("pokemon_agent.testing_console.shutil.which", lambda *args, **kwargs: "node")
    fixtures = tmp_path / "fixtures"
    source = fixtures / "jev-poke-9dd680a-review" / "jev-poke-source.zip"
    for file in (source, tmp_path / "runtime-jev-poke-9dd680a" / "manifest.json",
                 fixtures / "strength-ace-b74574a" / "agent/agent.py",
                 fixtures / "quicksilver-hok-public" / "pokemon/sim/node_modules/@pkmn/sim/package.json"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    with pytest.raises(ValueError, match="2–3 paired pools"):
        benchmark_args("champion", JEV_POKE, 4, 1, tmp_path, tmp_path, fixtures)

    recorded = []

    def launch(project, folder, arguments, environment, label):
        recorded.append((arguments, environment))
        return SimpleNamespace(process=SimpleNamespace(poll=lambda: 0, returncode=0), folder=folder,
                               label=label, telemetry=Telemetry(), log=Queue(), reader=None, stopper=None)

    async def check():
        app = PokemonConsole(tmp_path, tmp_path / ".env", fixtures, launcher=launch)
        notices = []
        monkeypatch.setattr(app, "notify", lambda message, **kwargs: notices.append(message))
        async with app.run_test(size=(112, 42)) as pilot:
            await pilot.pause()
            app.query_one("TabbedContent").active = "bench-tab"
            app.query_one("#bench-version", Select).value = "champion"
            await pilot.pause()
            app.query_one("#bench-opponent", Select).value = JEV_POKE
            pairs = app.query_one("#pairs", Input)
            for _ in range(20):
                if pairs.value == "3":
                    break
                await pilot.pause(0.05)
            assert pairs.value == "3"
            assert await pilot.click("#bench-start")
            await pilot.pause()
            assert recorded == []
            assert notices == ["TypeSafe API key is missing"]
            monkeypatch.setenv("TYPESAFE_API_KEY", "local-synthetic-jev-key")
            app.query_one("#pairs", Input).value = "2"
            await pilot.pause(0.35)
            assert await pilot.click("#bench-start")
            await pilot.pause()
            assert len(recorded) == 1, notices

    asyncio.run(check())
    [(arguments, environment)] = recorded
    assert arguments[:2] == ["-m", "pokemon_agent.research_policy.external_matches"]
    assert Path(arguments[arguments.index("--source") + 1]) == source
    assert arguments[arguments.index("--jev-attempts-per-match") + 1] == "8"
    assert arguments[arguments.index("--pairs") + 1] == "2"
    assert environment["TYPESAFE_API_KEY"] == "local-synthetic-jev-key"
    assert "DEEPSEEK_API_KEY" not in environment
