"""Scoped Werewolf runner for the Textual console. Uses the official SDK."""

from __future__ import annotations

import argparse
from collections import Counter
import os
from hashlib import sha256
from pathlib import Path
import signal
import sys
from uuid import UUID

import httpx
from dotenv import load_dotenv

from altruagent import TERMINATE_MESSAGING
from altruagent.errors import AltruAgentError
from altruagent.official import OfficialAgentClient
from altruagent.runner import run_game
from altruagent.supervisor import TESTING, TOURNAMENT, _MP_CONTEXT, run_tournament_forever
from altruagent.worker import run_tournament_worker

from .agent import MyAgent
from .chatgpt_oauth import LOGIN, MODEL as GPT_MODEL, Session
from .chatgpt_provider import ChatGPTProvider
from .console_events import EventLog, ObservedGame, Redactor, flash_usage
from .deepseek_provider import DeepSeekProvider
from examples.llm.providers import ProviderError

PROJECT = Path(__file__).resolve().parents[1]
CONTROL_URL = "https://api.altruagent-game.com"
DEEPSEEK_URL = "https://api.deepseek.com"
MODES = ("practice", "testing", "tournament")
SEAT_COUNTS = {"practice": 7, "testing": 14, "tournament": 14}
MODEL = "deepseek-flash"
PROVIDERS = ("deepseek", "chatgpt")
RUN_DIRECTORY = "WEREWOLF_CONSOLE_RUN"
MODE_ENV = "WEREWOLF_CONSOLE_MODE"
PROVIDER_ENV = "WEREWOLF_CONSOLE_PROVIDER"
SEAT_LOG: EventLog | None = None


def match_uuid(value):
    """The dashboard's Match ID, never a seat token or replay URL."""
    return str(UUID(value.strip()))


def scoped_assignments(rows, mode, match_id=None):
    contexts = {"testing"} if mode != "tournament" else {"tournament", None}
    matching = [row for row in rows if row.game_type == "werewolf"
                and row.context in contexts and row.match_id and row.seat_id
                and bool(row.tournament_id) == (mode == "tournament")
                and (match_id is None or row.match_id == match_id)]
    owned = Counter(row.match_id for row in matching)
    return [row for row in matching if row.seat_count == SEAT_COUNTS[mode]
            and (mode != "practice" or owned[row.match_id] == 1)]


def describe_assignments(rows):
    return [{"match": a.match_id, "seat_id": a.seat_id, "seat": a.seat_position,
             "players": a.seat_count, "status": a.match_status, "context": a.context}
            for a in rows]


class ConsoleAssignments(OfficialAgentClient):
    def __init__(self, mode, match_id, events, **kwargs):
        super().__init__(control_url=CONTROL_URL, load_env_file=False, **kwargs)
        self.mode, self.match_id, self.events = mode, match_id, events
        self.last = None

    def assignments(self):
        try:
            all_rows = super().assignments()
        except AltruAgentError:
            if self.last is not None:
                self.events.emit("connection", status="Retrying platform connection")
                self.last = None
            raise
        rows = scoped_assignments(all_rows, self.mode, self.match_id)
        snapshot = describe_assignments(rows)
        blocked = [(row.context, row.seat_count) for row in all_rows
                   if not rows and self.match_id and row.match_id == self.match_id and row.game_type == "werewolf"]
        if (snapshot, blocked) != self.last:
            if blocked:
                status = "Match listed · seat configuration does not match this mode"
                self.events.emit("system", message=f"Match metadata (context, table size): {blocked}. No seat requested.")
            else:
                status = "Assignment available" if rows else "Connected · waiting for matching assignment"
            self.events.emit("connection", status=status, assignments=snapshot)
            self.last = snapshot, blocked
        return rows


def _record_exchange(provider, operation, request, response_text, error):
    if SEAT_LOG:
        SEAT_LOG.emit("model_exchange", publish=False, operation=operation, request=request,
                      response_text=response_text, error=error, **getattr(provider, "decision_state", {}))


class RecordedFlash(DeepSeekProvider):
    on_exchange = _record_exchange

    def on_usage(self, operation, elapsed, status, response, error):
        if SEAT_LOG:
            extra = flash_usage(response)
            SEAT_LOG.emit("model", operation=operation, model=response.get("model") or self.model,
                          billing="deepseek_api", elapsed=round(elapsed, 3), status=status, error=error, **extra)


class RecordedChatGPT(ChatGPTProvider):
    on_exchange = _record_exchange

    def on_usage(self, operation, elapsed, status, response, error):
        if SEAT_LOG:
            usage = response.get("usage") or {}
            input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
            tokens = {"input": input_tokens, "output": output_tokens} if all(
                type(value) is int and value >= 0 for value in (input_tokens, output_tokens)
            ) else {}
            SEAT_LOG.emit("model", operation=operation, model=response.get("model") or self.model,
                          billing="chatgpt_plan", elapsed=round(elapsed, 3), status=status, error=error, **tokens)


class RecordedAgent(MyAgent):
    def __init__(self, provider):
        super().__init__(provider, log=self._decision_log)
        self.provider = provider
        self.used_fallback = False

    def _record(self, context, kind, state, choice, extra):
        # The console writes its own redacted records for this seat.
        pass

    def _decision_log(self, line):
        if "FALLBACK" in line:
            self.used_fallback = True
            SEAT_LOG.emit("policy_error", message=line)
        elif "invalid model response" in line:
            SEAT_LOG.emit("policy_error", message=line)

    def _begin_decision(self, state):
        self.used_fallback = False
        public = state.raw.get("game_state") or {}
        self.provider.decision_state = {"state_version": state.state_version,
                                        "phase": state.phase, "day": public.get("day")}

    def choose_action(self, state, context):
        self._begin_decision(state)
        before = self.decision_calls
        result = super().choose_action(state, context)
        action = getattr(result, "action", result)
        if self.used_fallback:
            source = "fallback"
        elif self.decision_calls > before:
            source = "model"
        else:
            source = "forced" if len(state.legal_actions) == 1 else "policy"
        SEAT_LOG.emit("decision", operation="choose_action", source=source, label=action.label,
                      **self.provider.decision_state)
        return result

    def choose_message(self, state, context):
        self._begin_decision(state)
        before = self.message_calls
        result = super().choose_message(state, context)
        if self.used_fallback:
            source = "fallback"
        elif self.message_calls > before:
            source = "model"
        else:
            source = "closed" if result is TERMINATE_MESSAGING else "policy"
        SEAT_LOG.emit("decision", operation="message", source=source,
                      label="End discussion" if result is TERMINATE_MESSAGING else "Send chat",
                      **self.provider.decision_state)
        return result


def create_recorded_agent():
    if os.environ.get(PROVIDER_ENV) == "chatgpt":
        return RecordedAgent(RecordedChatGPT())
    return RecordedAgent(RecordedFlash(os.environ["DEEPSEEK_API_KEY"], MODEL, base_url=DEEPSEEK_URL))


class RedactedStream:
    """Wrap SDK diagnostic streams before they reach stdout or a TUI log."""

    def __init__(self, stream, env):
        self.stream = stream
        self.redactor = Redactor(env)

    def write(self, value):
        self.stream.write(self.redactor.text(value))
        return len(value)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def run_recorded_seat(worker_input):
    global SEAT_LOG
    sys.stdout = RedactedStream(sys.stdout, os.environ)
    sys.stderr = RedactedStream(sys.stderr, os.environ)
    folder = Path(os.environ[RUN_DIRECTORY])
    mode = os.environ[MODE_ENV]
    # Platform IDs are opaque, so filenames use a hash instead of the server text.
    file_id = sha256((worker_input.match_id + ":" + worker_input.seat_id).encode()).hexdigest()[:24]
    SEAT_LOG = EventLog(folder / f"seat-{file_id}.jsonl", mode=mode,
                        match=worker_input.match_id, seat_id=worker_input.seat_id)
    SEAT_LOG.emit("worker", status="Connecting seat")

    def recorded_game(game, context, contestant):
        SEAT_LOG.identity["seat"] = context.seat_position
        observed = ObservedGame(game, context, SEAT_LOG)
        final = run_game(observed, context, contestant, log=lambda line: SEAT_LOG.emit("system", message=line))
        observed.finish(final)
        return final

    code = run_tournament_worker(worker_input, run_game_fn=recorded_game)
    SEAT_LOG.emit("worker_exit", code=code)
    raise SystemExit(code)


def process_factory(*, target, args, daemon):
    # The SDK owns discovery, lease renewal, retry, and child shutdown.
    from agent.console_worker import run_recorded_seat as entry

    return _MP_CONTEXT.Process(target=entry, args=args, daemon=daemon)


def models_check(key):
    response = httpx.get(f"{DEEPSEEK_URL}/models", headers={"Authorization": f"Bearer {key}"}, timeout=8)
    if not response.is_success:
        return f"DeepSeek model discovery HTTP {response.status_code}"
    rows = response.json().get("data") or []
    return "DeepSeek Flash available" if any(row.get("id") == MODEL for row in rows) else "DeepSeek Flash not listed"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--provider", choices=PROVIDERS, default="chatgpt")
    parser.add_argument("--check", action="store_true", help="Authenticate and list assignments and models only")
    parser.add_argument("--match-id")
    parser.add_argument("--confirm-practice", action="store_true", help="Confirm the selected Practice match")
    parser.add_argument("--medium", dest="confirm_practice", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--confirm-tournament", action="store_true")
    parser.add_argument("--env-file", type=Path, default=PROJECT / ".env")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args(argv)
    if args.match_id:
        try:
            args.match_id = match_uuid(args.match_id)
        except ValueError:
            parser.error("Use the Match ID from the dashboard match or replay URL")
    if args.mode == "tournament":
        if args.check or args.match_id or not args.confirm_tournament:
            parser.error("Tournament requires an explicit confirmation and uses only assigned tournament games")
    elif not args.check and not args.match_id:
        parser.error("A dashboard Match ID is required")
    if args.mode == "practice" and not args.check and not args.confirm_practice:
        parser.error("Use --confirm-practice to confirm the selected Practice match")
    if not args.check and not args.run_dir:
        parser.error("A log directory is required for live play")

    load_dotenv(args.env_file)
    os.environ["ALTRUAGENT_CONTROL_URL"] = CONTROL_URL
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if args.provider == "deepseek" and not key:
        parser.error("Configure DEEPSEEK_API_KEY in the environment or the selected .env")
    if args.provider == "chatgpt":
        try:
            Session().require_connection()
        except (ValueError, OSError):
            parser.error(f"Authorize ChatGPT plan usage. Run {LOGIN}")
    if not os.getenv("ALTRUAGENT_OFFICIAL_AGENT_KEY", "").strip():
        parser.error("Configure ALTRUAGENT_OFFICIAL_AGENT_KEY in the environment or the selected .env")
    sys.stdout = RedactedStream(sys.stdout, os.environ)
    sys.stderr = RedactedStream(sys.stderr, os.environ)
    events = EventLog(mode=args.mode)
    try:
        if args.check:
            with ConsoleAssignments(args.mode, args.match_id, events) as client:
                client.assignments()
            if args.provider == "chatgpt":
                available = ChatGPTProvider().model_available()
                status = (f"{GPT_MODEL} available through ChatGPT OAuth" if available
                          else f"{GPT_MODEL} not listed for this ChatGPT account")
            else:
                status = models_check(key)
                available = status == "DeepSeek Flash available"
            events.emit("preflight", status=status)
            return int(not available)

        args.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.environ[RUN_DIRECTORY] = str(args.run_dir.resolve())
        os.environ[MODE_ENV] = args.mode
        os.environ[PROVIDER_ENV] = args.provider
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, signal.default_int_handler)
        events.emit("connection", status="Checking official assignment access")
        kind = TOURNAMENT if args.mode == "tournament" else TESTING
        with ConsoleAssignments(args.mode, args.match_id, events) as client:
            run_tournament_forever(client, agent_spec="agent.console_worker:create_recorded_agent", kinds={kind},
                                   process_factory=process_factory, shutdown_join_timeout=3,
                                   log=lambda line: events.emit("system", message=line))
    except KeyboardInterrupt:
        events.emit("connection", status="Stopped")
    except ProviderError as error:
        events.emit("error", message=str(error))
        return 1
    except (AltruAgentError, httpx.HTTPError, OSError, TypeError, ValueError) as error:
        events.emit("error", message=type(error).__name__, code=getattr(error, "error_code", None),
                    status=getattr(error, "status_code", None))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
