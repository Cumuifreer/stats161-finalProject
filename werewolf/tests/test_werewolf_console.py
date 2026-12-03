import asyncio
import json
import os
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest

from agent import console_worker
from agent.console_events import EventLog, ObservedGame, flash_usage
from altruagent import DecisionContext, GameState
from altruagent.mcp_transport import MCPToolError
from altruagent.models import Message, OfficialAssignment
from altruagent.runner import run_game

MATCH_ID = str(UUID(int=4))
OTHER_ID = str(UUID(int=5))


def assignment(seat, *, match=MATCH_ID, count=7, context="testing", tournament_id=None, game="werewolf"):
    return OfficialAssignment(match, seat, game_type=game, seat_count=count, context=context,
                              tournament_id=tournament_id)


def test_practice_scope_requires_exact_non_tournament_werewolf_and_one_seat():
    own = assignment("own")
    other = assignment("other", match=OTHER_ID)
    formal = assignment("formal", count=14, context="tournament", tournament_id="event")
    legacy = assignment("legacy-formal", count=14, context=None, tournament_id="event")
    testing = assignment("test", match=OTHER_ID, count=14)
    rows = [own, other, formal, legacy, testing, assignment("pokemon", game="pokemon_vgc_doubles_draft"),
            assignment("unknown", context=None), assignment("ambiguous", context="tournament"),
            assignment("unknown-size", match=str(UUID(int=6)), count=None)]
    assert console_worker.scoped_assignments(rows, "practice", MATCH_ID) == [own]
    assert console_worker.scoped_assignments(rows + [assignment("second")], "practice", MATCH_ID) == []
    assert console_worker.scoped_assignments(rows, "testing", OTHER_ID) == [testing]
    assert console_worker.scoped_assignments(rows, "tournament") == [formal, legacy]


@pytest.mark.parametrize("args", [
    ["tournament"],
    ["tournament", "--check"],
    ["tournament", "--confirm-tournament", "--match-id", MATCH_ID],
    ["practice", "--match-id", MATCH_ID],
    ["practice", "--confirm-practice"],
    ["practice", "--medium"],
    ["testing", "--match-id", "incorrect"],
])
def test_entry_rejects_incomplete_credentials_to_play_without_network(args, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("No platform client should be constructed")
    monkeypatch.setattr(console_worker, "ConsoleAssignments", forbidden)
    with pytest.raises(SystemExit) as exc:
        console_worker.main(args)
    assert exc.value.code == 2


def test_usage_uses_distinct_cache_rates_and_keeps_unknown_usage_unknown():
    usage = flash_usage({"usage": {
        "prompt_tokens": 1_000_000, "completion_tokens": 1_000_000, "prompt_cache_hit_tokens": 500_000,
    }})
    assert usage["input_miss"] == 500_000
    assert usage["usd_low"] == pytest.approx(0.6765)
    assert usage["usd_high"] == pytest.approx(1.353)
    assert flash_usage({"usage": {"prompt_tokens": 100}}) == {}
    assert flash_usage({"usage": {"prompt_tokens": 100, "completion_tokens": 5}})["input_hit"] is None


def test_redaction_applies_to_disk_and_console(tmp_path, monkeypatch, capsys):
    token = "private-test-credential"
    monkeypatch.setenv("DEEPSEEK_API_KEY", token)
    path = tmp_path / "seat.jsonl"
    EventLog(path, mode="practice").emit("chat", message=f"\x1b[31m{token} Bearer pretend-session-xyz")
    disk = path.read_text()
    screen = capsys.readouterr().out
    assert "redacted" in disk and "redacted" in screen
    for leaked in (token, "pretend-session-xyz", "\x1b[31m"):
        assert leaked not in disk and leaked not in screen
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0


def fake_state(role, size, phase, version, *, sub_phase="day_vote", terminal=False):
    target = 6 if size == 7 else 7
    action = {"day_vote": "Vote", "night_wolf": "Kill", "night_seer": "Investigate"}[sub_phase]
    actions = [{"action_id": i, "label": f"{action} Player{i}"} for i in (target, 2)]
    if sub_phase == "day_vote":
        actions.append({"action_id": size, "label": "Abstain"})
    obs = f"Your role: {role.upper()}"
    if role == "wolf":
        obs += "\nYour fellow wolves: Player1" + (", Player3" if size == 14 else "")
    if role == "seer":
        obs += f"\nYour investigations: Player5 is wolf" + (f", Player{target} is villager" if terminal else "")
    raw = {
        "session_id": "session", "status": "completed" if terminal else "in_progress",
        "game_type": "werewolf", "phase": phase, "state_version": version, "your_position": 0,
        "observation": obs, "is_terminal": terminal, "is_current_actor": phase == "moving",
        "messaging_seconds_left": 9 if phase == "messaging" else None,
        "players": [{"position": s, "name": f"Player{s}"} for s in range(size)],
        "game_state": {"day": 2, "phase": sub_phase, "alive": [f"Player{s}" for s in range(size)],
                       "winner": ("wolf" if role == "wolf" else "villager") if terminal else None,
                       "vote_history": [{"day": 2, "votes": {"Player0": f"Player{target}"},
                                         "eliminated": f"Player{target}"}] if terminal else []},
        "legal_actions": {"actions": actions if phase == "moving" else []},
        "new_messages": [{"seq": 1, "sender": 1, "recipients": [], "content": "What is your vote?"}]
        if phase == "messaging" else [],
    }
    return GameState.from_mcp_state(raw)


def practice_roster(tier):
    return [{"position": i, "name": f"Reference {tier} (Player{i}, AWS)" if i else "Self-hosted"}
            for i in range(7)]


@pytest.mark.parametrize("tier", ["Easy", "Medium", "Strong"])
def test_practice_state_reports_reference_tier_only_for_a_uniform_roster(tier, tmp_path):
    path = tmp_path / "seat.jsonl"
    events = EventLog(path, mode="practice")
    context = DecisionContext(MATCH_ID, None, "werewolf", "agent", 0)
    observed = ObservedGame(None, context, events)
    view = fake_state("villager", 7, "messaging", 1)
    players = practice_roster(tier)
    view.raw["players"] = players[:-1]
    observed.observe(view)
    view.raw["players"] = players
    observed.observe(view)
    players[1] = {"position": 1, "name": "Other agent"}
    observed.observe(view)
    states = [row.get("reference_tier") for row in map(json.loads, path.read_text().splitlines())
              if row["kind"] == "state"]
    assert states == [None, tier, None]


@pytest.mark.parametrize("size", [7, 14])
@pytest.mark.parametrize("role", ["villager", "seer", "wolf"])
@pytest.mark.parametrize("billing", ["deepseek_api", "chatgpt_plan"])
def test_scripted_mcp_records_model_chat_actions_recovers_a_stale_vote_and_gets_result(
    size, role, billing, tmp_path, monkeypatch
):
    night_phase = {"seer": "night_seer", "wolf": "night_wolf"}.get(role)
    target = 6 if size == 7 else 7
    sent = []
    payloads = []
    monkeypatch.setattr("agent.agent.LOG_DIR", tmp_path)
    result_state = fake_state(role, size, "finished", 8, terminal=True)

    current_vote = fake_state(role, size, "moving", 4)
    current_vote.new_messages = [Message.from_dict(
        {"seq": 2, "sender": 3, "recipients": [], "type": "chat", "content": "Late public chat"}
    )]

    class Game:
        reads = iter([fake_state(role, size, "messaging", 3), current_vote,
                      fake_state(role, size, "moving", 5)])

        dropped = False

        def get_state(self):
            if not self.dropped:
                self.dropped = True
                raise MCPToolError("connection lost", status_code=503,
                                   error_code="RUNTIME_TEMPORARILY_UNAVAILABLE")
            return next(self.reads)

        def send_message(self, **kwargs):
            sent.append(kwargs)
            return {"accepted": True, "phase": "moving"}

        def get_messages(self, *, since):
            return {"messages": [
                {"seq": 2, "sender": 3, "recipients": [], "type": "chat", "content": "Late public chat"},
                {"seq": 3, "sender": 3, "recipients": [2], "type": "chat", "content": "Other seat only"},
            ]}

        def play_action(self, **kwargs):
            step = kwargs["state_version"]
            expected = 2 if role == "wolf" and step == 6 else target
            assert kwargs["action_id"] == str(expected)
            if step == 4:
                raise MCPToolError("state changed", status_code=None, error_code="STALE_STATE")
            if step == 5 and night_phase:
                return {"accepted": True, "state": fake_state(role, size, "moving", 6, sub_phase=night_phase).raw}
            return {"accepted": True, "state": result_state.raw}

        def get_result(self):
            return {"is_terminal": True, "status": "completed", "your_return": 1, "termination_reason": "completed"}

    def answer(request):
        schema_prompt = json.loads(request.content)
        chatgpt = billing == "chatgpt_plan"
        prompt = json.loads((schema_prompt["input"][0] if chatgpt else schema_prompt["messages"][1])["content"])
        payloads.append(prompt)
        output = ({"decision": "send", "recipient": None, "message": f"I will vote Player{target}."}
                  if prompt["decision"] == "message" else {"action_id": str(target), "reasoning_summary": "Table record"})
        if chatgpt:
            assert request.headers["authorization"] == "Bearer test-oauth-token"
            assert schema_prompt["store"] is False and schema_prompt["stream"] is True
            body = {"model": console_worker.GPT_MODEL, "usage": {"input_tokens": 100, "output_tokens": 15},
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(output)}]}]}
            return httpx.Response(200, text="data: " + json.dumps({"type": "response.completed", "response": body}) + "\n\n")
        body = {"model": "deepseek-flash", "choices": [{"message": {"content": json.dumps(output)}}],
                "usage": {"prompt_tokens": 100, "prompt_cache_hit_tokens": 50, "completion_tokens": 15}}
        return httpx.Response(200, json=body)

    path = tmp_path / "seat.jsonl"
    events = EventLog(path, mode="practice", match=MATCH_ID, seat=0, seat_id="seat0")
    monkeypatch.setattr(console_worker, "SEAT_LOG", events)
    transport = httpx.MockTransport(answer)
    if billing == "chatgpt_plan":
        session = SimpleNamespace(access_token=lambda *_: "test-oauth-token")
        provider = console_worker.RecordedChatGPT(session=session, transport=transport)
    else:
        provider = console_worker.RecordedFlash("test-api-key", "deepseek-flash", transport=transport)
    context = DecisionContext("session", None, "werewolf", "agent", 0)
    observed = ObservedGame(Game(), context, events)
    state = run_game(observed, context, console_worker.RecordedAgent(provider), sleep=lambda _: None)
    observed.finish(state)

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    calls = [row for row in rows if row["kind"] == "model"]
    assert len(calls) == (4 if role == "seer" else 3)
    assert {row["operation"] for row in calls} == {"message", "choose_action"}
    assert all(row["billing"] == billing and row["input"] == 100 for row in calls)
    if billing == "chatgpt_plan":
        assert all("usd_high" not in row for row in calls)
    else:
        assert all(row["usd_high"] > 0 for row in calls)
    exchanges = [row for row in rows if row["kind"] == "model_exchange"]
    assert len(exchanges) == len(calls)
    assert json.loads(exchanges[0]["response_text"])["decision"] == "send"
    assert exchanges[0]["request"]["model"] == provider.model and exchanges[0]["state_version"] == 3
    assert all(secret not in path.read_text() for secret in ("test-api-key", "test-oauth-token", "Authorization"))
    decisions = [row for row in rows if row["kind"] == "decision"]
    assert [(row["state_version"], row["source"]) for row in decisions] == (
        [(3, "model"), (4, "model"), (5, "model")]
        + ([(6, "policy" if role == "wolf" else "model")] if night_phase else [])
    )
    assert isinstance(sent[0]["content"], str)
    assert any("Late public chat" in str(p.get("recent_messages")) for p in payloads)
    assert "Other seat only" not in path.read_text()
    assert {"STALE_STATE", "RUNTIME_TEMPORARILY_UNAVAILABLE"} <= {
        row.get("code") for row in rows if row["kind"] == "sdk_error"
    }
    actions = [row for row in rows if row["kind"] == "action"]
    assert len(actions) == (2 if night_phase else 1) and all(a["accepted"] for a in actions)
    result = next(row for row in rows if row["kind"] == "result")
    assert result["role"] == role and result["course_points"] == (2 if role == "wolf" else 1)
    assert any(row["kind"] == "ballot" for row in rows)
    if role == "seer":
        assert any(row["kind"] == "check" and row["target"] == target for row in rows)


def test_textual_requires_second_confirmation_and_benchmark_only_reads(tmp_path):
    pytest.importorskip("textual")
    from textual.widgets import Button, DataTable, Input, Select, TabbedContent
    from agent.testing_console import WerewolfConsole

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "werewolf-mini-replay.json").write_text(json.dumps({"summary": {
        "full": {"seer": {"n": 3, "wins": 2, "points": 2 / 3}},
    }}))
    practice = logs / "console" / "practice-old"
    practice.mkdir(parents=True)
    identity = {"mode": "practice", "match": MATCH_ID, "seat_id": "old-seat", "seat": 0}
    past = [
        dict(identity, kind="snapshot", players=practice_roster("Strong")),
        dict(identity, kind="result", role="villager", outcome="lost", course_points=0),
    ]
    (practice / "seat-old.jsonl").write_text("\n".join(map(json.dumps, past)))
    launches = []

    async def exercise():
        app = WerewolfConsole(project=tmp_path)
        app.begin = lambda *a, **kw: launches.append((a, kw))
        async with app.run_test(size=(105, 31)) as pilot:
            tabs = app.query_one(TabbedContent)
            assert tabs.active == "practice-tab" and not launches
            assert app.query_one("#model-provider", Select).value == "chatgpt"
            assert app.query_one("#practice-seats", DataTable).get_row_at(0)[1] == "Strong"
            await pilot.click("#--content-tab-benchmark-tab")
            await pilot.pause()
            assert app.query_one("#benchmark-table", DataTable).row_count == 1
            await pilot.click("#benchmark-refresh")
            assert not launches
            await pilot.click("#--content-tab-tournament-tab")
            await pilot.pause()
            await pilot.click("#tournament-start")
            assert app.screen.query_one("#confirm-start", Button).disabled
            await pilot.press("escape")
            assert not launches
            await pilot.click("#tournament-start")
            app.screen.query_one("#confirm-word", Input).value = "TOURNAMENT"
            await pilot.pause()
            await pilot.click("#confirm-start")
            assert launches[-1] == (("tournament",), {"match_id": None})
            await pilot.click("#--content-tab-practice-tab")
            app.query_one("#practice-match", Input).value = MATCH_ID
            await pilot.pause()
            await pilot.click("#practice-start")
            app.screen.query_one("#confirm-word", Input).value = "MEDIUM"
            await pilot.pause()
            assert app.screen.query_one("#confirm-start", Button).disabled
            app.screen.query_one("#confirm-word", Input).value = "PRACTICE"
            await pilot.pause()
            await pilot.click("#confirm-start")
            assert launches[-1] == (("practice",), {"match_id": MATCH_ID})

    asyncio.run(exercise())


def test_chatgpt_button_only_launches_oauth_login(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    from agent import testing_console
    from textual.widgets import Button, Static

    calls = []
    authorized = False

    class Process:
        returncode = None

        async def wait(self):
            nonlocal authorized
            authorized = True
            self.returncode = 0
            return 0

    async def launch(*args, **kwargs):
        calls.append((args, kwargs))
        return Process()

    def require_connection(self):
        if not authorized:
            raise ValueError("Authorization required")

    monkeypatch.setattr(testing_console, "create_subprocess_exec", launch)
    monkeypatch.setattr(testing_console.Session, "require_connection", require_connection)

    async def exercise():
        app = testing_console.WerewolfConsole(project=tmp_path)
        async with app.run_test(size=(105, 31)) as pilot:
            hint = app.query_one("#model-login-hint", Static)
            assert "authorization required" in str(hint.render())
            assert not calls
            await pilot.click("#model-login")
            await app.workers.wait_for_complete()
            assert len(calls) == 1
            args, options = calls[0]
            assert args[1:] == ("-m", "agent.chatgpt_oauth", "login")
            assert options["cwd"] == tmp_path
            assert "authorized locally" in str(hint.render())
            assert not app.query_one("#model-login", Button).disabled
            assert app.job is None

    asyncio.run(exercise())
