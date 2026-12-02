from collections import Counter
import json
from queue import Queue

import pytest

from altruagent.models import DecisionContext, GameState, OfficialAssignment, SeatGrant
from altruagent.errors import PlatformError
from altruagent.runner import run_game
from altruagent.supervisor import TOURNAMENT, run_tournament_forever
from altruagent.worker import EXIT_CONNECTION_LOST, EXIT_SUCCESS, run_tournament_worker

from pokemon_agent import console_worker, release_live
from pokemon_agent.chatgpt_oauth import MODEL as GPT
from pokemon_agent.game import BATTLE, DRAFT, GAME_TYPE, PREVIEW, Decision, make_decision
from pokemon_agent.research_ai85.providers import FLASH, JEV
from pokemon_agent.tournament_live import FullTournamentAgent


def make_state(session, phase, version, *, low_clock=False):
    if phase == DRAFT:
        template = {"card_id": "fixture"}
        observation = {"available_cards": [template], "rosters": {"p1": [], "p2": []}, "pick_number": 1}
        action_id = "draft_pick:fixture"
    elif phase == PREVIEW:
        roster = ["pikachu", "gyarados", "arcanine", "rillaboom"]
        template = {"type": "select_lineup", "roster": roster}
        observation = {"your_roster": [{"species": mon} for mon in roster], "opponent_roster": []}
        action_id = "select_lineup"
    else:
        template = {"type": "doubles_turn", "slots": [
            {"slot": 0, "options": [{"type": "move", "move_id": "protect", "targets": [0]}]},
            {"slot": 1, "options": [{"type": "pass"}]},
        ]}
        observation = {"turn": version, "clock": {"decision_seconds_left": 50,
                                                   "bank_seconds_left": .1 if low_clock else 420}}
        action_id = "doubles_turn"
    decision = make_decision(phase, observation, [template], "p1")
    state = GameState.from_mcp_state({
        "session_id": session, "game_type": GAME_TYPE, "status": "in_progress", "phase": phase,
        "state_version": version, "observation": observation, "is_current_actor": True, "is_terminal": False,
        "legal_actions": {"actions": [{"action_id": action_id, "input": {"action": template}}]},
        "next_actions": [{"tool": "play_action"}],
    })
    return state, decision


class ScriptedSearch:
    def __init__(self, _, *, seen, failure):
        self.requests = Queue()
        self.seen = seen
        self.failure = failure
        self.battle_model = FLASH

    def receive(self, deadline):
        if self.requests.empty():
            return {"ready": True}
        request = self.requests.get_nowait()
        self.battle_model = request.get("battle_model", self.battle_model)
        self.seen.append(request)
        decision = Decision.from_snapshot(request["decision"])
        if decision.phase == BATTLE and self.failure:
            self.failure.pop()
            raise TimeoutError()
        models = {PREVIEW: JEV, BATTLE: self.battle_model}
        model = models.get(decision.phase)
        sources = {PREVIEW: "showdown_preview", BATTLE: "showdown", DRAFT: "learned_draft"}
        api = [{"model_requested": model, "outcome": "response", "accepted": True}] if model else []
        return {"action": decision.actions[0], "source": sources[decision.phase] + (f"+{model}" if model else ""),
                "metadata": None, "api": api}

    def close(self):
        pass


class LocalGame:
    def __init__(self, context, stages):
        self.session_id = context.session_id
        self.turns = [make_state(self.session_id, phase, i, low_clock=low)
                      for i, (phase, low) in enumerate(stages)]
        self.terminal = GameState.from_mcp_state({"session_id": self.session_id, "game_type": GAME_TYPE,
                                                 "status": "completed", "is_terminal": True, "observation": {}})
        self.step = 0

    def get_state(self):
        return self.turns[self.step][0] if self.step < len(self.turns) else self.terminal

    def play_action(self, *, action_id, action, state_version):
        state, decision = self.turns[self.step]
        assert state.state_version == state_version
        decision.validate(action)
        self.step += 1
        return {"accepted": True, "state": self.get_state().raw}

    def get_result(self):
        return {"is_terminal": True, "status": "completed", "termination_reason": "completed"}


@pytest.mark.parametrize("battle_model", [FLASH, GPT])
def test_offline_starter_dispatches_consecutive_tournament_matches_and_recovers(tmp_path, monkeypatch, capsys, battle_model):
    import altruagent.official
    import altruagent.supervisor

    monkeypatch.setenv("ALTRUAGENT_OFFICIAL_AGENT_KEY", "local-fixture")
    monkeypatch.setenv("POKEMON_CAPTURE_DIR", str(tmp_path / "decisions"))
    monkeypatch.setenv("POKEMON_CONSOLE_USAGE_FILE", str(tmp_path / "api-usage.jsonl"))
    preflight = []
    monkeypatch.setattr(release_live, "preflight", lambda *, battle_model=FLASH: preflight.append(battle_model))
    assigned = [
        OfficialAssignment("first", "first", GAME_TYPE, context="tournament", tournament_id="local-event"),
        OfficialAssignment("second", "second", GAME_TYPE, tournament_id="local-event"),
    ]
    ignored = [
        OfficialAssignment("testing", "testing", GAME_TYPE, context="testing", tournament_id="local-event"),
        OfficialAssignment("wrong-game", "wrong-game", "werewolf", context="tournament", tournament_id="local-event"),
        OfficialAssignment("unknown", "unknown", GAME_TYPE, context="unrelated", tournament_id="local-event"),
        OfficialAssignment("no-event", "no-event", GAME_TYPE, context="tournament"),
    ]
    listings = iter([None, [assigned[0], *ignored], assigned[:1], assigned[:1], [assigned[1]], []])
    attempts, grants, seen, contexts, exits = Counter(), [], [], [], []
    elapsed = 0.

    class LocalOfficial:
        control_url = "https://tournament.invalid"

        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

        def close(self):
            pass

        def assignments(self):
            rows = next(listings)
            if rows is None:
                raise PlatformError("simulated discovery failure", status_code=503)
            return rows

        def grant(self, seat_id, execution_id):
            grants.append(seat_id)
            return SeatGrant("local-grant", "p1", seat_id, self.control_url, seat_position=0, game_type=GAME_TYPE)

    def simulate(game, context, agent):
        contexts.append(context)
        interrupted = context.session_id == "first" and attempts["first"] == 1
        recovering = context.session_id == "first" and not interrupted
        if recovering:
            stages = [(BATTLE, True), (BATTLE, False), (BATTLE, False)]
        else:
            stages = [(DRAFT, False), (PREVIEW, False)]
            if not interrupted:
                stages.append((BATTLE, False))
        try:
            terminal = run_game(LocalGame(context, stages), context, agent)
            if interrupted:
                game.contacted = True
                raise PlatformError("simulated seat disconnect", status_code=503)
            return terminal
        finally:
            agent.close()

    class LocalProcess:
        def __init__(self, *, target, args, daemon):
            self.worker_input, = args

        def start(self):
            attempts[self.worker_input.seat_id] += 1
            self.exitcode = run_tournament_worker(self.worker_input, official_factory=LocalOfficial, run_game_fn=simulate)
            exits.append(self.exitcode)

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    def launch_agent(*, battle_model=FLASH):
        fail = [True] if attempts["first"] == 2 and not attempts["second"] else []
        return FullTournamentAgent("fixture", worker_type=lambda assets: ScriptedSearch(assets, seen=seen, failure=fail),
                                   resume_dir=tmp_path / "recovery", battle_model=battle_model)

    def advance(_):
        nonlocal elapsed
        elapsed += 65.

    def simulate_supervisor(client, *, kinds, agent_spec, **kwargs):
        assert kinds == {TOURNAMENT}
        factory = "tournament_gpt" if battle_model == GPT else "tournament"
        assert agent_spec == f"pokemon_agent.console_worker:{factory}"
        run_tournament_forever(client, kinds=kinds, agent_spec=agent_spec, process_factory=LocalProcess,
                               max_iterations=6, now=lambda: elapsed, sleep=advance, **kwargs)

    monkeypatch.setattr(altruagent.official, "OfficialAgentClient", LocalOfficial)
    monkeypatch.setattr(altruagent.supervisor, "run_tournament_forever", simulate_supervisor)
    monkeypatch.setattr(console_worker, "tournament", launch_agent)
    flags = ["--chatgpt"] if battle_model == GPT else []
    console_worker.main(["--tournament", *flags, "--env-file", str(tmp_path / "absent.env")])
    assert preflight == [battle_model]
    assert grants == ["first", "first", "second"]
    assert exits == [EXIT_CONNECTION_LOST, EXIT_SUCCESS, EXIT_SUCCESS]
    assert all(context.tournament_id == "local-event" for context in contexts)
    recovered = [request for request in seen if request.get("restore", {}).get("preview")]
    assert recovered and all(request["limits"][JEV] == 0 for request in recovered)
    fresh_drafts = [request for request in seen if request["decision"]["phase"] == DRAFT]
    assert len(fresh_drafts) == 2 and all(request["restore"] == {} for request in fresh_drafts)
    receipts = [json.loads(line) for path in (tmp_path / "decisions/receipts").glob("*.jsonl")
                for line in path.read_text().splitlines()]
    assert len(receipts) == 8 and all(row["accepted"] for row in receipts)
    assert {"clock_fallback", "timeout_fallback", f"showdown+{battle_model}"} <= {row["source"] for row in receipts}
    usage = [json.loads(line) for line in (tmp_path / "api-usage.jsonl").read_text().splitlines()]
    assert Counter(row["model_requested"] for row in usage) == {JEV: 2, battle_model: 2}
    log = capsys.readouterr().out
    assert "Assignment discovery recovered" in log and "Tournament recovery loaded" in log
    assert log.count("Match finished.") == 2
    assert "local-grant" not in log and "local-fixture" not in log


def test_tournament_keeps_confirmed_preview_and_each_request_budget_across_provider_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("POKEMON_CAPTURE_DIR", str(tmp_path / "decisions"))
    context = DecisionContext("match", "event", GAME_TYPE, "p1", 0)
    seen = []
    for model, phases in ((FLASH, [DRAFT, PREVIEW, BATTLE]), (GPT, [BATTLE]), (FLASH, [BATTLE])):
        agent = FullTournamentAgent("fixture", worker_type=lambda assets: ScriptedSearch(assets, seen=seen, failure=[]),
                                    resume_dir=tmp_path / "recovery", battle_model=model)
        try:
            run_game(LocalGame(context, [(phase, False) for phase in phases]), context, agent)
        finally:
            agent.close()

    preview, switching, switching_back = seen[1], seen[-2], seen[-1]
    assert switching["battle_model"] == GPT
    assert switching["limits"] == {JEV: 0, GPT: release_live.LIMITS[FLASH]}
    assert switching_back["limits"] == {JEV: 0, FLASH: release_live.LIMITS[FLASH] - 1}
    assert switching["restore"] == switching_back["restore"]
    original = Decision.from_snapshot(preview["decision"])
    restored = Decision.from_snapshot(switching["restore"]["preview"])
    assert restored.observation == original.observation and restored.actions == original.actions
    assert switching["restore"]["selected"] == original.actions[0]
    checkpoint = json.loads(next((tmp_path / "recovery").glob("*.json")).read_text())
    assert checkpoint["limits"] == {JEV: 0, FLASH: release_live.LIMITS[FLASH] - 2, GPT: release_live.LIMITS[FLASH] - 1}


def test_tournament_does_not_restore_rejected_preview(tmp_path, monkeypatch):
    monkeypatch.setenv("POKEMON_CAPTURE_DIR", str(tmp_path / "decisions"))
    context = DecisionContext("match", "event", GAME_TYPE, "p1", 0)
    seen = []
    agent = FullTournamentAgent("fixture", worker_type=lambda assets: ScriptedSearch(assets, seen=seen, failure=[]),
                               resume_dir=tmp_path / "recovery")
    try:
        preview, _ = make_state("match", PREVIEW, 12)
        with pytest.raises(ValueError, match="only accepts Tournament"):
            agent.choose_action(preview, DecisionContext("match", None, GAME_TYPE, "p1", 0))
        agent.choose_action(preview, context)
        agent.on_action_result({"error": "STALE_STATE", "detail": "private response text"}, context)
        checkpoint = json.loads(next((tmp_path / "recovery").glob("*.json")).read_text())
        assert "preview" not in checkpoint["history"]
        moving, _ = make_state("match", BATTLE, 0)
        agent.choose_action(moving, context)
        assert "preview" not in seen[-1]["restore"]
        receipt = agent.receipts.read_text()
        assert json.loads(receipt)["error_code"] == "STALE_STATE"
        assert "private response" not in receipt
    finally:
        agent.close()


def test_tournament_preflight_and_cli_conflicts_never_construct_platform_client(tmp_path, monkeypatch):
    import altruagent.official

    calls = []

    def unexpected(**kwargs):
        pytest.fail("Offline check or invalid flags reached the platform client")

    monkeypatch.setenv("ALTRUAGENT_OFFICIAL_AGENT_KEY", "local-fixture")
    monkeypatch.setattr(altruagent.official, "OfficialAgentClient", unexpected)
    monkeypatch.setattr(release_live, "preflight", lambda *, battle_model=FLASH: calls.append(battle_model))
    console_worker.main(["--tournament", "--check", "--env-file", str(tmp_path / "absent.env")])
    console_worker.main(["--tournament", "--chatgpt", "--check", "--env-file", str(tmp_path / "absent.env")])
    assert calls == [FLASH, GPT]
    for args in (["--tournament", "--variant", "full"], ["--tournament", "--match-id", "fixture"],
                 ["--variant", "flash", "--chatgpt"]):
        with pytest.raises(SystemExit) as stopped:
            console_worker.main(args)
        assert stopped.value.code == 2
