"""Textual Werewolf console for live platform sessions and historical experiments."""

from __future__ import annotations

import argparse
from asyncio import create_subprocess_exec
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
import sys
from threading import Thread
from time import monotonic

from dotenv import dotenv_values
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, RichLog, Select, Static, TabbedContent, TabPane

from .chatgpt_oauth import LOGIN, MODEL as GPT_MODEL, Session
from .console_events import EVENT_PREFIX, PHASE_NAMES, Redactor, practice_reference_tier, private_file
from .console_worker import MODES, PROJECT, match_uuid


def launch_worker(args, *, project):
    return subprocess.Popen([sys.executable, "-u", "-m", "agent.console_worker", *args],
                            cwd=project, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1,
                            start_new_session=os.name == "posix",
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)


def signal_worker(process, *, force=False):
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGINT)
        elif process.poll() is None:
            if force:
                process.kill()
            else:
                process.send_signal(signal.CTRL_BREAK_EVENT)
    except ProcessLookupError:
        pass


@dataclass
class Job:
    mode: str
    check: bool
    process: subprocess.Popen
    folder: Path
    redactor: Redactor
    lines: Queue = field(default_factory=Queue)
    stop_at: float | None = None
    eof: bool = False

    def read_output(self):
        with self.process.stdout as pipe:
            try:
                with open(self.folder / "run.log", "a", encoding="utf-8", opener=private_file) as log:
                    for raw in pipe:
                        line = self.redactor.text(raw.rstrip("\r\n"))
                        log.write(line + "\n")
                        log.flush()
                        self.lines.put(line)
            except OSError:
                self.lines.put("Could not write run.log; stopping worker.")
                signal_worker(self.process)
            finally:
                self.lines.put(None)


@dataclass
class Seat:
    match: str
    position: int | None = None
    role: str | None = None
    status: str = "Assigned"
    day: int | None = None
    phase: str | None = None
    result: str | None = None
    points: int | None = None
    platform: float | None = None
    calls: int = 0
    errors: int = 0
    known_usage: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    low: float = 0
    high: float = 0
    reference_tier: str | None = None
    plan_calls: int = 0

    def price(self):
        api_calls = self.calls - self.plan_calls
        plan = "ChatGPT plan" if self.plan_calls else ""
        if plan and not api_calls:
            return plan
        if not self.known_usage:
            api = "Unknown" if api_calls else "Pending"
        else:
            suffix = "*" if api_calls != self.known_usage else ""
            api = f"${self.low:.6f}–${self.high:.6f}{suffix}"
        return f"{api} · {plan}" if plan else api

    def update(self, row):
        kind = row["kind"]
        self.position = row.get("seat", self.position)
        self.role = row.get("role") or self.role
        if kind == "worker":
            self.status = row["status"]
        elif kind == "state":
            self.status = "Eliminated · watching" if row.get("eliminated") else row.get("status") or "Connected"
            self.day, self.phase = row.get("day"), row.get("phase")
            if self.phase == "moving":
                self.phase = row.get("sub_phase") or self.phase
            self.reference_tier = row.get("reference_tier", self.reference_tier)
        elif kind == "snapshot" and row.get("mode") == "practice":
            tier = practice_reference_tier(row.get("players") or [], self.position)
            if tier is not None:
                self.reference_tier = tier
        elif kind == "result":
            self.status = "Finished"
            self.result = row.get("outcome") or "Unknown"
            self.points = row.get("course_points")
            self.platform = row.get("platform_return")
        elif kind == "worker_exit" and self.result is None:
            self.status = "Worker stopped" if row.get("code") == 0 else f"Worker exited ({row.get('code')})"
        elif kind == "model":
            self.calls += 1
            self.errors += bool(row.get("error"))
            if "input" in row and "output" in row:
                self.tokens_in += row["input"]
                self.tokens_out += row["output"]
            if row.get("billing") == "chatgpt_plan":
                self.plan_calls += 1
            elif "usd_high" in row:
                self.known_usage += 1
                self.low += row["usd_low"]
                self.high += row["usd_high"]
        elif kind in {"sdk_error", "policy_error", "error"}:
            self.errors += 1


def benchmark_rows(log_dir):
    groups = {}
    for path in sorted(log_dir.glob("werewolf-*.json")):
        stem = path.stem
        group = stem.removesuffix("-replay").removesuffix("-canonical")
        priority = 2 if stem.endswith("-replay") else 1 if stem.endswith("-canonical") else 0
        if group not in groups or groups[group][0] < priority:
            groups[group] = priority, path
    for group, (_, path) in groups.items():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for variant, summary in report.get("summary", {}).items():
            for role in ("villager", "seer", "wolf"):
                row = summary.get(role)
                if row and row.get("n"):
                    yield (group.removeprefix("werewolf-"), variant, role,
                           f"{row['wins']}/{row['n']}", f"{row['points']:+.3f}",
                           show_pct(row.get("vote_hit")), show_pct(row.get("wolf_check")),
                           str(row.get("fallbacks", "—")))


def show_pct(value):
    return f"{value:.0%}" if value is not None else "—"


def format_event(row):
    kind = row["kind"]
    if kind == "chat":
        to = ",".join(str(s) for s in row.get("recipients") or ())
        channel = f"→ {to}" if to else "Public"
        return f"Chat · Player{row.get('sender')} · {channel} · {row.get('message', '')}"
    if kind == "ballot":
        votes = ", ".join(f"{v} → {t}" for v, t in (row.get("votes") or {}).items())
        return f"Ballot day {row.get('day')} · out: {row.get('eliminated') or 'none'} · {votes}"
    if kind == "death":
        return f"Eliminated · {row.get('player')} ({row.get('role')}) · {row.get('cause')}"
    if kind == "check":
        return f"Private check · Player{row['target']} is {row['result']}"
    if kind == "action":
        label = PHASE_NAMES.get(row.get("phase"), "Action")
        status = "accepted" if row.get("accepted") is True else "rejected" if row.get("accepted") is False else "receipt unmarked"
        return f"{label} · {row.get('label') or row.get('action_id')} · {status}"
    if kind == "message_receipt":
        return f"Discussion · {row.get('type')} · accepted={row.get('accepted', 'unknown')}"
    if kind == "model":
        usage = f" · {row['input']} in / {row['output']} out" if "input" in row else " · usage unavailable"
        return f"LLM · {row.get('model')} · {row['operation']} · {row['elapsed']}s{usage} · {row.get('error') or 'response'}"
    if kind == "decision":
        return f"Decision · {row['label']} · source: {row['source']}"
    if kind == "result":
        return f"Result · {row.get('role')} · {row.get('outcome') or 'unknown'} · course pts {row.get('course_points')} · platform {row.get('platform_return')}"
    if kind == "state":
        timer = row.get("discussion_seconds")
        timer_text = f" · {timer}s discussion left" if timer is not None else ""
        return f"State · {row.get('status')} · day {row.get('day')} · {row.get('phase')} / {row.get('sub_phase')} · {row.get('role') or 'role pending'}{timer_text}"
    if kind == "connection":
        refs = " ".join(dict.fromkeys(a["match"] for a in row.get("assignments", [])))
        return f"{row['status']}" + (f" · {refs}" if refs else "")
    if kind == "sdk_error":
        return f"MCP · {row.get('tool')} · {row.get('code') or row.get('message')}"
    if kind == "worker_exit":
        return f"Worker exit · {row.get('code')}"
    return str(row.get("message") or row.get("status") or kind)


class ConfirmStart(ModalScreen[bool]):
    BINDINGS = [("escape", "cancel", "Cancel")]
    DEFAULT_CSS = """
    ConfirmStart { align: center middle; }
    #confirm-dialog { width: 64; max-width: 95%; height: auto; padding: 1 2;
        background: $surface; border: round $warning; }
    #confirm-dialog Static { height: auto; margin-bottom: 1; }
    #confirm-dialog Input { margin-bottom: 1; }
    """

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.word = "TOURNAMENT" if mode == "tournament" else "PRACTICE"

    def compose(self):
        with Vertical(id="confirm-dialog"):
            if self.mode == "tournament":
                yield Static("Connect to official Werewolf Tournament?")
                yield Static("The agent will play assigned 14-seat rounds. The platform clock continues if the runner stops.")
            else:
                yield Static("Attach to this 7-seat Practice match?")
                yield Static("The browser sets the difficulty. Model calls use the selected provider.")
            yield Input(placeholder=f"Type {self.word}", id="confirm-word")
            with Horizontal(classes="buttons"):
                yield Button("Cancel", id="cancel-start")
                yield Button("Connect", id="confirm-start", variant="warning", disabled=True)

    def on_mount(self):
        self.query_one("#cancel-start", Button).focus()

    def action_cancel(self):
        self.dismiss(False)

    @on(Input.Changed, "#confirm-word")
    def validate_word(self, event):
        self.query_one("#confirm-start", Button).disabled = event.value.strip() != self.word

    @on(Button.Pressed)
    def confirm(self, event):
        event.stop()
        self.dismiss(event.button.id == "confirm-start"
                     and self.query_one("#confirm-word", Input).value.strip() == self.word)


class WerewolfConsole(App):
    TITLE = "Werewolf Agent"
    VERTICAL_BREAKPOINTS = [(0, "-compact"), (27, "-tall")]
    BINDINGS = [("ctrl+q", "close_console", "Stop and exit"), ("ctrl+l", "clear_log", "Clear view")]
    CSS = """
    Screen { layout: vertical; }
    #status, #location { height: auto; padding: 0 1; }
    #model-controls { height: auto; margin: 0 1; }
    .field-label { width: 9; padding-top: 1; color: $text-muted; }
    #model-provider { width: 37; max-width: 52%; margin-right: 1; }
    #model-login-hint { width: 1fr; height: auto; margin-top: 1; color: $text-muted; }
    #location { color: $text-muted; }
    TabbedContent { height: 1fr; }
    TabPane { padding: 0 1; height: 1fr; overflow-y: auto; }
    .section { height: auto; text-style: bold; margin-top: 1; }
    .buttons { height: 3; margin-bottom: 1; }
    Button { margin-right: 1; }
    .hint { height: auto; color: $text-muted; margin-bottom: 1; }
    .match-field { height: 3; margin-bottom: 1; }
    .match-id { width: 1fr; max-width: 52; }
    Screen.-compact TabPane .hint, Screen.-compact .match-field { margin-bottom: 0; }
    DataTable { height: 1fr; min-height: 5; }
    #live-log { height: 1fr; border: round $primary; }
    #log-filter { margin: 1 0; }
    """

    def __init__(self, project=PROJECT, env_file=None, *, launcher=launch_worker):
        super().__init__()
        self.project = project
        self.env_file = env_file or project / ".env"
        self.launcher = launcher
        self.job = None
        self.signing_in = False
        self.exit_after_stop = False
        self.statuses = {mode: "Idle" for mode in MODES}
        self.seats = {mode: {} for mode in MODES}
        self.log_rows = deque(maxlen=2200)

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("Idle", id="status", markup=False)
        with Horizontal(id="model-controls"):
            yield Label("Model", classes="field-label")
            yield Select(((f"{GPT_MODEL} · ChatGPT OAuth", "chatgpt"), ("DeepSeek Flash", "deepseek")),
                         value="chatgpt", allow_blank=False, id="model-provider")
            yield Button("Sign in to ChatGPT", id="model-login")
            yield Static("", id="model-login-hint", markup=False)
        with TabbedContent(initial="practice-tab"):
            for mode, heading, guide in (
                ("practice", "Practice · 7 seats", "Choose difficulty and check your Practice budget on the Testing dashboard."),
                ("testing", "Class rehearsal · 14 seats", "Create or join a 14-seat Testing match with a self-hosted seat."),
                ("tournament", "Official tournament · 14 seats", "Connect to play your assigned rounds."),
            ):
                with TabPane(mode.title(), id=f"{mode}-tab"):
                    yield Static(heading, classes="section")
                    yield Static(guide, classes="hint", markup=False)
                    if mode != "tournament":
                        with Horizontal(classes="match-field"):
                            yield Label("Match ID", classes="field-label")
                            yield Input(placeholder="Paste ID from dashboard", id=f"{mode}-match", classes="match-id")
                    with Horizontal(classes="buttons"):
                        if mode != "tournament":
                            yield Button("Check", id=f"{mode}-check")
                        yield Button(f"Start {mode.title()}", id=f"{mode}-start",
                                     variant="warning" if mode == "tournament" else "success")
                        yield Button("Stop", id=f"{mode}-stop", variant="error", disabled=True)
                    yield Static("", id=f"{mode}-totals", classes="hint", markup=False)
                    yield DataTable(id=f"{mode}-seats", cursor_type="row", zebra_stripes=True)
            with TabPane("Benchmark", id="benchmark-tab"):
                yield Static("Historical runs · role breakdown", classes="section")
                yield Button("Refresh", id="benchmark-refresh")
                yield Static("", id="benchmark-summary", classes="hint", markup=False)
                yield DataTable(id="benchmark-table", cursor_type="row", zebra_stripes=True)
            with TabPane("Live Log", id="log-tab"):
                yield Input(placeholder="Filter by match, mode, event or text", id="log-filter")
                yield RichLog(id="live-log", max_lines=1500, markup=False, wrap=True)
        yield Static("", id="location", markup=False)
        yield Footer()

    def on_mount(self):
        for mode in MODES:
            self.query_one(f"#{mode}-seats", DataTable).add_columns(
                "Match", *(("Ref. tier",) if mode == "practice" else ()),
                "Seat", "Role", "State", "Day / Phase", "Result", "Course pt", "Platform",
                "LLM", "Errors", "Model usage",
            )
        self.query_one("#benchmark-table", DataTable).add_columns(
            "Run", "Variant", "Role", "Wins", "Pts/game", "Vote hit", "Wolf check", "Fallback",
        )
        self.refresh_benchmarks()
        self.show_chatgpt_status()
        self.load_history()
        self.refresh_status()
        self.set_interval(0.15, self.drain)

    def show_chatgpt_status(self):
        try:
            Session().require_connection()
        except (ValueError, OSError):
            status = "Signed out"
        else:
            status = "Signed in"
        self.query_one("#model-login-hint", Static).update(status)

    @work(exclusive=True)
    async def sign_in_chatgpt(self):
        self.signing_in = True
        self.refresh_status()
        hint = self.query_one("#model-login-hint", Static)
        hint.update("Approve ChatGPT plan usage in your browser")
        process = None
        try:
            process = await create_subprocess_exec(
                sys.executable, "-m", "agent.chatgpt_oauth", "login",
                cwd=self.project, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if await process.wait() == 0:
                self.show_chatgpt_status()
            else:
                hint.update(f"Sign-in failed. Run {LOGIN} for details.")
        except OSError:
            hint.update(f"Sign-in could not start. Run {LOGIN} for details.")
        finally:
            if process is not None and process.returncode is None:
                with suppress(ProcessLookupError):
                    process.terminate()
                await process.wait()
            self.signing_in = False
        self.refresh_status()

    def refresh_benchmarks(self):
        table = self.query_one("#benchmark-table", DataTable)
        table.clear()
        rows = list(benchmark_rows(self.project / "logs"))
        table.add_rows(rows)
        phrase = f"{len(rows)} role summaries · read-only" if rows else "No local benchmark reports found."
        self.query_one("#benchmark-summary", Static).update(phrase)

    def load_history(self):
        root = self.project / "logs" / "console"
        # Recent completed and interrupted worker captures remain useful after a restart.
        for folder in sorted(root.glob("*/"), key=lambda path: path.name.split("-", 1)[-1])[-20:]:
            for path in sorted(folder.glob("seat-*.jsonl")):
                try:
                    with path.open(encoding="utf-8") as stream:
                        for line in stream:
                            try:
                                row = json.loads(line)
                            except ValueError:
                                continue
                            kind = row.get("kind")
                            if kind == "model_exchange" or (kind == "snapshot" and row.get("mode") != "practice"):
                                continue
                            if kind:
                                self.apply_event(row, live=False)
                except OSError:
                    continue
        self.redraw_log()

    def refresh_status(self):
        text = "  |  ".join(f"{mode.title()} · {status}" for mode, status in self.statuses.items() if status != "Idle")
        self.query_one("#status", Static).update(text or "Idle")
        for mode, seats in self.seats.items():
            active = [s for s in seats.values() if s.result is None and not s.status.startswith(("Worker", "Seen"))]
            history = sorted(seats.values(), key=lambda s: s.result is not None)
            table = self.query_one(f"#{mode}-seats", DataTable)
            selected = table.cursor_row
            table.clear()
            table.add_rows([
                (s.match[:12], *((s.reference_tier or "—",) if mode == "practice" else ()),
                 s.position if s.position is not None else "—", s.role or "—", s.status,
                 f"{s.day or '—'} / {s.phase or '—'}", s.result or "—",
                 f"{s.points:+g}" if s.points is not None else "—",
                 str(s.platform) if s.platform is not None else "—",
                 str(s.calls), str(s.errors), s.price())
                for s in history
            ])
            if history:
                table.move_cursor(row=min(selected, len(history) - 1), scroll=False)
            totals = self.query_one(f"#{mode}-totals", Static)
            if not seats:
                totals.update("No seats yet")
                continue
            finished = [s for s in seats.values() if s.result is not None]
            net = sum(s.points for s in finished if s.points is not None)
            tally = f"{len(active)} active · {len(finished)} finished · {net:+g} course-equivalent points"
            detail = f" · {sum(s.tokens_in for s in seats.values()):,} in / {sum(s.tokens_out for s in seats.values()):,} out"
            if plan_calls := sum(s.plan_calls for s in seats.values()):
                detail += f" · {plan_calls} ChatGPT plan calls"
            if any("*" in s.price() for s in seats.values()):
                detail += "  (* partial cost)"
            totals.update(tally + detail)
        busy = self.job is not None or self.signing_in
        self.query_one("#model-provider", Select).disabled = busy
        self.query_one("#model-login", Button).disabled = busy
        for mode in MODES:
            self.query_one(f"#{mode}-start", Button).disabled = busy
            self.query_one(f"#{mode}-stop", Button).disabled = self.job is None or self.job.mode != mode or self.job.stop_at is not None
            if mode != "tournament":
                self.query_one(f"#{mode}-check", Button).disabled = busy

    def apply_event(self, row, *, live=True):
        mode, kind = row.get("mode"), row.get("kind")
        if mode not in MODES or not kind:
            return
        if kind == "connection":
            self.statuses[mode] = row.get("status", "Connected")
            rows = row.get("assignments", [])
            assigned_seats = {a["seat_id"] for a in rows}
            if live and self.job and not self.job.check and "assignments" in row:
                for seat_id, seat in self.seats[mode].items():
                    if seat_id not in assigned_seats and seat.result is None and not seat.status.startswith("Worker"):
                        seat.status = "Seen · no active assignment"
            for a in rows:
                seat = self.seats[mode].setdefault(a["seat_id"], Seat(a["match"], a.get("seat")))
                if not (self.job and self.job.check) and seat.result is None and seat.status.startswith("Seen"):
                    seat.status = "Assigned"
                if self.job and self.job.check and seat.result is None:
                    seat.status = "Seen · read-only"
        elif kind == "preflight":
            self.statuses[mode] = "Platform connected · " + row.get("status", "Model check unknown")
        elif kind == "error" and not row.get("seat_id"):
            self.statuses[mode] = "Connection error · see Live Log"
        if (seat_id := row.get("seat_id")) and (match := row.get("match")):
            seat = self.seats[mode].setdefault(seat_id, Seat(match))
            seat.update(row)
            if not live and seat.result is None and not seat.status.startswith("Worker"):
                seat.status = "Seen · previous run"
        if kind not in {"snapshot", "model_exchange"}:
            details = format_event(row)
            tag = f"[{mode.upper()}{' ' + row['match'][:12] if row.get('match') else ''}]"
            if row.get("seat") is not None:
                tag += f" P{row['seat']}"
            self.add_log(f"{tag} {details}", draw=live)

    def add_log(self, line, *, draw=True):
        self.log_rows.append(line)
        if draw and self.query_one("#log-filter", Input).value.casefold() in line.casefold():
            self.query_one("#live-log", RichLog).write(Text(line))

    @on(Input.Changed, "#log-filter")
    def redraw_log(self):
        viewer = self.query_one("#live-log", RichLog)
        needle = self.query_one("#log-filter", Input).value.casefold()
        viewer.clear()
        for line in self.log_rows:
            if needle in line.casefold():
                viewer.write(Text(line))

    def action_clear_log(self):
        self.log_rows.clear()
        self.query_one("#live-log", RichLog).clear()

    def drain(self):
        job = self.job
        if job is None:
            return
        dirty = False
        for _ in range(200):
            try:
                line = job.lines.get_nowait()
            except Empty:
                break
            if line is None:
                job.eof = True
                break
            dirty = True
            if line.startswith(EVENT_PREFIX):
                try:
                    row = json.loads(line[len(EVENT_PREFIX):])
                    self.apply_event(row)
                    continue
                except (ValueError, TypeError, KeyError):
                    pass
            self.add_log(f"[{job.mode.upper()}] {line}")
        if job.stop_at is not None and monotonic() >= job.stop_at:
            signal_worker(job.process, force=True)
        exitcode = job.process.poll()
        if exitcode is not None and not job.eof:
            signal_worker(job.process, force=True)
        if job.eof and exitcode is not None:
            self.job = None
            if not job.check or job.stop_at is not None:
                self.statuses[job.mode] = "Stopped" if job.stop_at is not None else f"Runner exited ({exitcode})"
                for seat in self.seats[job.mode].values():
                    if seat.result is None:
                        seat.status = "Seen · runner stopped"
            elif exitcode != 0 and self.statuses[job.mode] == "Checking":
                self.statuses[job.mode] = "Check failed · see Live Log"
            dirty = True
            if self.exit_after_stop:
                self.exit()
        if dirty:
            self.refresh_status()

    def begin(self, mode, *, match_id=None, check=False):
        if self.job is not None or self.signing_in:
            return
        if not check and mode != "tournament" and match_id is None:
            self.notify("Paste the Match ID from the dashboard first.", severity="warning")
            return
        folder = self.project / "logs" / "console" / f"{mode}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        provider = self.query_one("#model-provider", Select).value
        args = [mode, "--provider", str(provider), "--env-file", str(self.env_file)]
        if match_id:
            args.extend(["--match-id", match_id])
        if check:
            args.append("--check")
        else:
            args.extend(["--run-dir", str(folder)])
            if mode == "practice":
                args.append("--confirm-practice")
            if mode == "tournament":
                args.append("--confirm-tournament")
        try:
            folder.mkdir(mode=0o700, parents=True)
            redact = Redactor({**dotenv_values(self.env_file), **os.environ})
            process = self.launcher(args, project=self.project)
        except OSError:
            self.notify("Could not start the console worker.", severity="error")
            return
        self.job = Job(mode, check, process, folder, redact)
        self.statuses[mode] = "Checking" if check else "Starting runner"
        self.query_one("#location", Static).update(f"Logs · {folder}")
        Thread(target=self.job.read_output, daemon=True).start()
        self.refresh_status()

    @on(Button.Pressed)
    def command(self, event):
        mode, command = event.button.id.split("-", 1)
        if mode == "model":
            self.sign_in_chatgpt()
            return
        if mode == "benchmark":
            self.refresh_benchmarks()
            return
        if command == "stop":
            self.stop()
            return
        match_id = None
        if mode != "tournament":
            raw = self.query_one(f"#{mode}-match", Input).value
            if raw.strip():
                try:
                    match_id = match_uuid(raw)
                except ValueError:
                    self.notify("Use the Match ID UUID from the dashboard.", severity="warning")
                    return
        if command == "check":
            self.begin(mode, match_id=match_id, check=True)
        elif mode in {"practice", "tournament"}:
            if mode == "practice" and match_id is None:
                self.notify("Paste the Match ID from the dashboard first.", severity="warning")
                return
            self.push_screen(ConfirmStart(mode), lambda okay: self.begin(mode, match_id=match_id) if okay else None)
        else:
            self.begin(mode, match_id=match_id)

    def stop(self):
        if self.job is not None and self.job.stop_at is None:
            self.job.stop_at = monotonic() + 5
            self.statuses[self.job.mode] = "Stopping"
            signal_worker(self.job.process)
            self.refresh_status()

    def action_close_console(self):
        if self.job is None:
            self.exit()
            return
        self.exit_after_stop = True
        self.stop()

    def on_unmount(self):
        if self.job is not None:
            signal_worker(self.job.process, force=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=PROJECT / ".env")
    args = parser.parse_args(argv)
    WerewolfConsole(env_file=args.env_file.expanduser().resolve()).run()


if __name__ == "__main__":
    main()
