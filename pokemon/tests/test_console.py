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
    ABRA, ALPHAMON, CHAMPIONS_FAST, CHAMPIONS_SEARCH, GPT_LABEL, JEV_POKE, QUICKSILVER_JEV, QUICKSILVER_JEV_LABEL, RELEASE_LABEL,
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


def test_live_log_renders_battle_choices_and_results_once(tmp_path):
    folder = tmp_path / "results" / "battle"
    folder.mkdir(parents=True)
    frame = {"kind": "decision", "match": "42/p1", "seat": "p1", "source": "showdown+deepseek-flash",
             "decision_ms": 840, "decision": {"phase": "moving", "observation": {"turn": 2,
                 "active": [{"species": "ironhands", "hp": .63, "boosts": {"atk": -2}}, None],
                 "opponents": [{"species": "garchomp", "hp": .10, "status": "slp"}, None]}},
             "action": {"slot_0": {"type": "move", "move_id": "fakeout", "target": 1}, "slot_1": {"type": "pass"}},
             "api": [{"model_requested": "deepseek-flash", "accepted": True, "changed": True, "replayed": True}],
             "decision_path": {"search_action": {"slot_0": {"type": "move", "move_id": "drainpunch", "target": 1}},
                               "review": "changed", "spent_fake_out_slots": [0], "legal": 18, "eligible": 18,
                               "sleep_worlds": [{"status": [{"species": "garchomp", "attempts": 1, "min": 1, "max": 3}]}]}}
    result = {"kind": "events", "match": "42/p1", "events": ["|turn|2", "|move|p1a: Iron Hands|Fake Out||[still]",
              "|-fail|p1a: Iron Hands", "|-hint|Fake Out only works on your first turn out.", "|turn|3",
              "|move|p2a: Garchomp|Scale Shot|p1a: Iron Hands", "|-crit|p1a: Iron Hands",
              "|-damage|p1a: Iron Hands|12/100", "|-hitcount|p1a: Iron Hands|3",
              "|-heal|p1a: Iron Hands|18/100|[from] item: Leftovers"]}
    (folder / "42-p1.jsonl").write_text(json.dumps(frame) + "\n" + json.dumps(result) + "\n")
    telemetry = Telemetry()
    lines = telemetry.poll(tmp_path)
    display = "\n".join(line for _, line in lines)
    assert "ironhands 63% atk-2" in display and "garchomp 10% SLP" in display
    assert "fakeout → foe garchomp" in display and "changed choice" in display
    assert "changed choice · replayed" in display
    assert "Search   ironhands drainpunch" in display and "Fake Out spent" in display
    assert "garchomp 1–3 left" in display and "▰▰▰▱▱" in display
    used = next(i for i, (_, line) in enumerate(lines) if "T2 resolved" in line and "used Fake Out" in line)
    failure = next(i for i, (style, line) in enumerate(lines) if style == "yellow" and "Iron Hands failed" in line)
    assert used < failure and display.count("Iron Hands failed") == 1
    assert "Fake Out only works" in lines[failure][1]
    assert lines[failure + 1][0] == "dim" and "T3 resolved" in lines[failure + 1][1]
    assert "Critical hit on p1a Iron Hands" in lines[failure + 1][1]
    assert "p1a Iron Hands hit 3 times" in lines[failure + 1][1]
    assert "p1a Iron Hands HP 18/100 from item: Leftovers" in lines[failure + 1][1]
    assert telemetry.poll(tmp_path) == []


def test_live_log_names_forced_replacement_and_search_fallback():
    from pokemon_agent.battle_log import log_lines

    switch = {"slot_0": {"type": "switch", "species": "garchomp"}, "slot_1": {"type": "pass"}}
    board = {"turn": 4, "active": [{"species": "ironhands", "hp": 0}, None]}
    row = {"source": "joint", "seat": "p1", "decision": {"phase": "moving", "observation": board},
           "action": switch, "decision_path": {"search_action": switch, "search_reason": "forced replacement"}}
    lines, _ = log_lines(row, "42/p1", 4)
    assert sum("switch to garchomp" in line for _, line in lines) == 1
    assert "Forced replacement" in lines[-1][1]
    board["active"][0]["hp"] = .5
    row["decision_path"]["search_reason"] = "no completed search world"
    lines, _ = log_lines(row, "42/p1", 4)
    assert "Selected" in lines[-1][1] and "no completed search world" in lines[-1][1]


def test_live_log_identifies_gpt_as_the_battle_reviewer():
    from pokemon_agent.battle_log import log_lines
    from pokemon_agent.chatgpt_oauth import MODEL

    action = {"slot_0": {"type": "pass"}}
    row = {"source": "showdown", "seat": "p1", "action": action,
           "decision": {"phase": "moving", "observation": {"turn": 2}},
           "decision_path": {"search_action": action, "review_model": MODEL, "review": "changed"}}
    lines, _ = log_lines(row, "42/p1", 2)
    assert any(f"{MODEL} changed" in line for _, line in lines)


def test_live_log_groups_preview_forecasts_by_lead_pair():
    from pokemon_agent.battle_log import log_lines

    row = {"seat": "p1", "decision": {"phase": "team_preview"},
           "action": {"leads": ["arcanine", "rillaboom"],
                      "bring": ["arcanine", "rillaboom", "tinglu", "porygon2"]}}
    lines, _ = log_lines(row, "42/p1", None)
    assert len(lines) == 1
    row["forecast"] = {"forecast": [({"leads": ["ironvaliant", "incineroar"]}, .34),
                                     ({"leads": ["cresselia", "gholdengo"]}, .38),
                                     ({"leads": ["incineroar", "ironvaliant"]}, .28)]}
    lines, _ = log_lines(row, "42/p1", None)
    assert lines[-1] == ("dim", "[42/p1] p1 Opponent lead forecast   "
                                "incineroar / ironvaliant 62% · cresselia / gholdengo 38%")


def test_live_log_match_filter_restores_recent_hidden_rows(tmp_path):
    from textual.widgets import RichLog, TabbedContent

    async def check():
        app = PokemonConsole(tmp_path, tmp_path / ".env")
        async with app.run_test(size=(112, 42)) as pilot:
            app.query_one(TabbedContent).active = "log-tab"
            await pilot.pause()
            log = app.query_one(RichLog)
            app._write_log(log, "bench", "", "[42/p1] Opening", match="42/p1")
            app._write_log(log, "bench", "", "[42/p2] Opening", match="42/p2")
            match = app.query_one("#log-match", Input)
            match.value = "42/p2"
            await pilot.pause()
            assert [line.text.strip() for line in log.lines] == ["Bench   [42/p2] Opening"]
            match.value = ""
            await pilot.pause()
            assert len(log.lines) == 2

    asyncio.run(check())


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
            app.query_one("#testing-adviser", Select).value = "full"
            await pilot.pause()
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
            app.query_one("#bench-adviser", Select).value = "full"
            await pilot.pause()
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


@pytest.mark.parametrize("group", ["testing", "bench"])
def test_console_launches_gpt_by_default(tmp_path, monkeypatch, group):
    from pokemon_agent.chatgpt_oauth import MODEL, Session

    monkeypatch.setenv("ALTRUAGENT_OFFICIAL_AGENT_KEY", "local-test-fixture")
    monkeypatch.setenv("TYPESAFE_API_KEY", "local-jev-fixture")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-key-fixture")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr("pokemon_agent.testing_console.shutil.which", lambda *args, **kwargs: "node")
    attempts = []

    def launch(project, folder, arguments, environment, label):
        attempts.append((arguments, environment, label))
        return SimpleNamespace(process=SimpleNamespace(poll=lambda: 0, returncode=0), folder=folder,
                               label=label, telemetry=Telemetry(), log=Queue(), reader=None, stopper=None, model=None)

    async def check():
        app = PokemonConsole(tmp_path, tmp_path / ".env", launcher=launch)
        monkeypatch.setattr(Session, "require_connection", lambda self: {})
        async with app.run_test(size=(112, 42)) as pilot:
            app.query_one(TabbedContent).active = f"{group}-tab"
            await pilot.pause()
            assert app.query_one(f"#{group}-adviser", Select).value == "gpt"
            label_id = "#bench-matchup" if group == "bench" else "#testing-agent"
            assert GPT_LABEL in str(app.query_one(label_id, Static).render())
            assert await pilot.click(f"#{group}-start")
            await pilot.pause()

    asyncio.run(check())
    [(args, env, label)] = attempts
    assert MODEL in label
    assert "OPENAI_API_KEY" not in env and "DEEPSEEK_API_KEY" not in env
    assert env["TYPESAFE_API_KEY"] == "local-jev-fixture"
    if group == "testing":
        assert args[-2:] == ["--variant", "gpt"]
    else:
        assert "--chatgpt" in args and "ALTRUAGENT_OFFICIAL_AGENT_KEY" not in env


@pytest.mark.parametrize("adviser", ["full", "gpt"])
def test_console_tournament_requires_confirmation_and_stops_its_runner(tmp_path, monkeypatch, adviser):
    from pokemon_agent.chatgpt_oauth import MODEL, Session

    monkeypatch.setenv("ALTRUAGENT_OFFICIAL_AGENT_KEY", "local-official")
    monkeypatch.setenv("TYPESAFE_API_KEY", "local-jev")
    monkeypatch.setenv("OPENAI_API_KEY", "local-openai-unused")
    if adviser == "gpt":
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.setattr(Session, "require_connection", lambda self: {})
    else:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "local-flash")
    launches = []
    stops = []

    def launch(project, folder, arguments, environment, label):
        assert environment["ALTRUAGENT_OFFICIAL_AGENT_KEY"] == "local-official"
        if adviser == "gpt":
            assert MODEL in label
            assert "OPENAI_API_KEY" not in environment and "DEEPSEEK_API_KEY" not in environment
        else:
            assert label == RELEASE_LABEL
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
            select = app.query_one("#tournament-adviser", Select)
            assert select.value == "gpt"
            if adviser == "full":
                select.value = adviser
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
            expected = ["-m", "pokemon_agent.console_worker", "--tournament"]
            if adviser == "gpt":
                expected.append("--chatgpt")
            assert launches == [expected]
            assert tabs.active == "log-tab"
            assert "Waiting for Pokémon Tournament" in str(app.query_one("#status", Static).render())
            assert app.query_one("#testing-start", Button).disabled
            tabs.active = "tournament-tab"
            await pilot.pause()
            assert await pilot.click("#tournament-stop")
            await pilot.pause()
            assert stops == launches and app.runs["tournament"].process.poll() == 0

    asyncio.run(check())
