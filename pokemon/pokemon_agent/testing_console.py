"""Textual console for starting and observing existing Pokémon runners."""
import argparse
from collections import deque
import json
from pathlib import Path
from queue import Empty
from secrets import randbelow
import shutil
from threading import Thread

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, RichLog, Select, Static, TabbedContent, TabPane

from .chatgpt_oauth import DEFAULT_EFFORT, MODEL as GPT, Session
from .console_jobs import (
    GPT_LABEL, KEYS, QUICKSILVER_JEV, QUICKSILVER_JEV_LABEL, RELEASE_LABEL,
    launch, read_env, release_benchmark_args, run_folder, testing_args,
)
from .console_study import StudyProgress


DEFAULT_PAIRS = "4"
LIVE_MODES = ("testing", "tournament")
ADVISERS = ((f"{GPT} · ChatGPT OAuth · {DEFAULT_EFFORT}", "gpt"), ("DeepSeek Flash · frozen champion", "full"))


class ConfirmTournament(ModalScreen[bool]):
    BINDINGS = [("escape", "cancel", "Cancel")]
    DEFAULT_CSS = """
    ConfirmTournament { align: center middle; }
    #tournament-dialog {
        width: 58; height: auto; padding: 1 2;
        background: $surface; border: round $warning;
    }
    #tournament-dialog Static { height: auto; margin-bottom: 1; }
    """

    def __init__(self, adviser):
        super().__init__()
        self.adviser = adviser

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="tournament-dialog"):
            yield Static("Connect to official Pokémon Tournament?")
            yield Static("This plays any formal Pokémon games assigned to your agent, including subsequent rounds.")
            yield Static(self.adviser, markup=False)
            with Horizontal(classes="buttons"):
                yield Button("Cancel", id="cancel-tournament")
                yield Button("Connect", id="confirm-tournament", variant="warning")

    def on_mount(self):
        self.query_one("#cancel-tournament", Button).focus()

    def action_cancel(self):
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed):
        event.stop()
        self.dismiss(event.button.id == "confirm-tournament")


class PokemonConsole(App):
    TITLE="Pokémon Agent"
    SUB_TITLE="Testing, Tournament and local benchmarks"
    BINDINGS=[("ctrl+q","close","Stop and exit"),("ctrl+l","clear_log","Clear view")]
    CSS="""
    Screen { layout: vertical; }
    #status { height: auto; max-height: 8; color: $text; padding: 0 1; }
    TabbedContent { height: 1fr; }
    TabPane { padding: 0 1; height: 1fr; }
    .line { height: auto; min-height: 3; margin-bottom: 1; }
    .line Label { width: 15; color: $text-muted; padding-top: 1; }
    .line Input { width: 1fr; }
    .line Select { width: 1fr; }
    .matchup { height: auto; margin: 1 0; text-style: bold; }
    .buttons { height: 3; }
    Button { margin-right: 1; }
    #live-log { height: 1fr; border: round $primary; }
    .hint { color: $text-muted; height: auto; margin: 1 0; }
    #location { height: auto; color: $text-muted; }
    """

    def __init__(self,project,env_file,*,launcher=launch,study=None):
        super().__init__()
        self.project=project
        self.env_file=env_file
        self.launcher=launcher
        self.runs={}
        self.environment={}
        self.closing=False
        self.study = study
        self.study_rows = None
        self.log_rows = deque(maxlen=3000)
        self.log_filter = ""

    def compose(self)->ComposeResult:
        yield Header()
        yield Static("",id="status",markup=False)
        with TabbedContent():
            with TabPane("Testing",id="testing-tab"):
                with VerticalScroll():
                    yield Static(GPT_LABEL, id="testing-agent", classes="matchup", markup=False)
                    with Horizontal(classes="line"):
                        yield Label("Battle adviser")
                        yield Select(ADVISERS, value="gpt", allow_blank=False, id="testing-adviser")
                    with Horizontal(classes="line"):
                        yield Label("Match ID")
                        yield Input(placeholder="Optional • leave blank to watch Pokémon Testing",id="match-id")
                    with Horizontal(classes="buttons"):
                        yield Button("Start Testing",id="testing-start",variant="success")
                        yield Button("Stop",id="testing-stop",variant="error",disabled=True)
                    yield Static("Create or join a match on the Testing dashboard.",classes="hint")
            with TabPane("Tournament", id="tournament-tab"):
                with VerticalScroll():
                    yield Static(GPT_LABEL, id="tournament-agent", classes="matchup", markup=False)
                    with Horizontal(classes="line"):
                        yield Label("Battle adviser")
                        yield Select(ADVISERS, value="gpt", allow_blank=False, id="tournament-adviser")
                    yield Static("Connects to assigned official Pokémon matches and waits for subsequent rounds.", classes="hint")
                    with Horizontal(classes="buttons"):
                        yield Button("Start Tournament", id="tournament-start", variant="warning")
                        yield Button("Stop Tournament", id="tournament-stop", variant="error", disabled=True)
                    yield Static("", id="tournament-logs", classes="hint", markup=False)
            with TabPane("Benchmark",id="bench-tab"):
                with VerticalScroll():
                    yield Static(f"{GPT_LABEL}\nvs {QUICKSILVER_JEV_LABEL}",
                                 id="bench-matchup", classes="matchup", markup=False)
                    with Horizontal(classes="line"):
                        yield Label("Battle adviser")
                        yield Select(ADVISERS, value="gpt", allow_blank=False, id="bench-adviser")
                    with Horizontal(classes="line"):
                        yield Label("Card-pool pairs")
                        yield Input(value=DEFAULT_PAIRS,id="pairs",type="integer")
                    with Horizontal(classes="line"):
                        yield Label("Seed")
                        yield Input(placeholder="Fresh random seed",id="seed",type="integer")
                    with Horizontal(classes="buttons"):
                        yield Button("Run Benchmark",id="bench-start",variant="success")
                        yield Button("Stop",id="bench-stop",variant="error",disabled=True)
                    yield Static("Each pool runs twice with seats swapped. Jev usage is billed separately.",classes="hint")
            with TabPane("Live log",id="log-tab"):
                with Horizontal(classes="line"):
                    yield Label("Filter match")
                    yield Input(placeholder="Match tag or seed shown in brackets", id="log-match")
                yield RichLog(id="live-log",max_lines=1500,markup=False,wrap=True)
            if self.study is not None:
                with TabPane("Study", id="study-tab"):
                    yield Static(str(self.study.folder), classes="hint", markup=False)
                    yield DataTable(id="study-results", cursor_type="row")
        yield Static("",id="location",markup=False)
        yield Footer()

    def on_mount(self):
        self.environment=read_env(self.env_file)
        self.set_interval(.25,self.refresh_runs)
        self.refresh_runs()
        if self.study is not None:
            table = self.query_one("#study-results", DataTable)
            table.add_columns("Group", "Full games", "Artifacts", *self.study.arms)
            self.set_interval(1.0, self.refresh_study)
            self.refresh_study()

    def refresh_study(self):
        rows = self.study.rows()
        if rows != self.study_rows:
            table = self.query_one("#study-results", DataTable)
            table.clear()
            table.add_rows(rows)
            self.study_rows = rows

    def on_button_pressed(self,event):
        group,action=event.button.id.split("-",1)
        if action=="stop":
            run=self.runs.get(group)
            if run:
                run.phase="Stopping"
                run.stop()
            return
        if group == "tournament":
            adviser = GPT_LABEL if self.query_one("#tournament-adviser", Select).value == "gpt" else RELEASE_LABEL
            self.push_screen(ConfirmTournament(adviser), self._confirm_tournament)
        else:
            self._start_run(group)

    def _confirm_tournament(self, confirmed):
        if confirmed:
            self._start_run("tournament")

    def _run_active(self, group):
        run = self.runs.get(group)
        return run is not None and run.process.poll() is None

    @on(Select.Changed, "#testing-adviser, #tournament-adviser, #bench-adviser")
    def show_adviser(self, event):
        label = GPT_LABEL if event.value == "gpt" else RELEASE_LABEL
        if event.select.id == "bench-adviser":
            self.query_one("#bench-matchup", Static).update(f"{label}\nvs {QUICKSILVER_JEV_LABEL}")
        else:
            self.query_one(f"#{event.select.id.removesuffix('-adviser')}-agent", Static).update(label)

    def _start_run(self, group):
        if self.closing or self._run_active(group):
            return
        try:
            if group in LIVE_MODES and any(self._run_active(mode) for mode in LIVE_MODES if mode != group):
                raise ValueError("Stop the other official runner before starting this mode.")
            self.environment=read_env(self.env_file)
            env=self.environment.copy()
            chatgpt = self.query_one(f"#{group}-adviser", Select).value == "gpt"
            if group in LIVE_MODES and not env.get(KEYS[0]):
                raise ValueError("Official Agent key is missing from your environment file")
            if not env.get("TYPESAFE_API_KEY"):
                raise ValueError("TypeSafe API key is missing")
            if chatgpt:
                Session().require_connection()
                env.pop("OPENAI_API_KEY", None)
                env.pop("DEEPSEEK_API_KEY", None)
            elif not env.get("DEEPSEEK_API_KEY"):
                raise ValueError("DeepSeek API key is missing")
            folder=run_folder(self.project/"captures/console")
            if group=="testing":
                arguments=testing_args("gpt" if chatgpt else "full",self.query_one("#match-id",Input).value.strip())
            elif group == "tournament":
                arguments = ["-m", "pokemon_agent.console_worker", "--tournament", *(["--chatgpt"] if chatgpt else [])]
            else:
                pairs=int(self.query_one("#pairs",Input).value)
                seed=int(self.query_one("#seed",Input).value or 1+randbelow(536870910))
                env.pop(KEYS[0],None)
                env.pop("OPENAI_API_KEY",None)
                if not shutil.which("node",path=env.get("PATH")):
                    raise ValueError("Install Node.js to run the Showdown benchmark")
                arguments=release_benchmark_args(pairs,seed,folder,chatgpt=chatgpt)
            run=self.launcher(self.project,folder,arguments,env,GPT_LABEL if chatgpt else RELEASE_LABEL)
            self.runs[group]=run
            if group == "tournament":
                self.query_one("#tournament-logs", Static).update(f"Logs  •  {folder}")
            self.query_one("#location",Static).update(str(folder))
            self.query_one(TabbedContent).active="log-tab"
        except (OSError,ValueError) as error:
            self.notify(str(error),severity="error")
        self.refresh_runs()

    def refresh_runs(self):
        try:
            log=self.query_one("#live-log",RichLog)
            status_widget=self.query_one("#status",Static)
        except Exception:
            return
        status=[]
        costs={}
        for group in (*LIVE_MODES, "bench"):
            run=self.runs.get(group)
            active=self._run_active(group)
            other_live = group in LIVE_MODES and any(self._run_active(mode) for mode in LIVE_MODES if mode != group)
            self.query_one(f"#{group}-start",Button).disabled=active or other_live or self.closing
            self.query_one(f"#{group}-stop",Button).disabled=not active or bool(run.stopper)
            if run is None:
                status.append(f"{group.capitalize()}  •  Idle")
                continue
            while True:
                try:
                    line=run.log.get_nowait()
                except Empty:
                    break
                try:
                    structured=json.loads(line) if line.startswith("{") else {}
                except ValueError:
                    structured={}
                if isinstance(structured,dict) and structured.get("console")=="model":
                    run.model=f"{structured['label']} ({structured['state']})"
                elif group in LIVE_MODES and isinstance(structured,dict) and structured.get("console")==group:
                    run.phase=structured["state"]
                elif group == "tournament" and line == "Starting match...":
                    run.phase = "Starting assigned match"
                elif group == "tournament" and line.startswith("Waiting for your next game"):
                    run.phase = "Waiting for next assignment"
                elif "Match finished" in line:
                    run.phase="Match finished"
                elif group=="bench" and ("completed" in line.lower() or " / 2" in line):
                    run.phase="Paired games running"
                self._write_log(log, group, "", line)
            for style, line in run.telemetry.poll(run.folder):
                match = line[1:].split("]", 1)[0]
                self._write_log(log, group, style, line, match=match)
            if not active:
                code=run.process.returncode
                run.phase="Stopped" if run.stopper else ("Completed" if code==0 else f"Exited ({code})")
            sites = list(run.telemetry.sites.items()) if group in LIVE_MODES else []
            if group == "tournament":
                sites = [] if run.phase == "Waiting for next assignment" else sites[-1:]
            phase="  |  ".join(f"{seat} {p}"+(f" turn {turn}" if turn else "")+
                               (f" • {source}" if source else "") +
                               (f" • {elapsed:.0f} ms" if isinstance(elapsed, (float, int)) else "")
                               for seat,(p,turn,source,elapsed) in sites[-3:])
            status.append(f"{group.capitalize()}  •  {run.phase}  •  {run.label}"+(f"  •  {phase}" if phase else ""))
            if group == "bench" and active and run.telemetry.completed_games:
                status.append(f"Benchmark  •  {run.telemetry.completed_games} completed games")
            if group in LIVE_MODES:
                status.append(f"Model  •  {run.model}")
            if group == "bench" and not active and not run.stopper and (
                run.reader is None or not run.reader.is_alive()
            ):
                for name, wins, games, interval, method in run.telemetry.finish_benchmark(run.folder):
                    score = f"{wins}/{games} wins ({wins / games:.1%})"
                    scope = f"{name}  •  " if name and name != QUICKSILVER_JEV else ""
                    limits = f"  •  95% {method} {interval[0]:.1%}–{interval[1]:.1%}" if interval else ""
                    status.append(f"{scope}{score}{limits}")
                summary = run.telemetry.release_summary
                if clocks := summary.get("candidate_clocks"):
                    phases = "  ".join(f"{label} {clocks[phase]['p95_ms'] / 1000:.2f}s"
                                       for phase, label in (("draft", "Draft"), ("team_preview", "Preview"), ("moving", "Battle"))
                                       if clocks.get(phase, {}).get("p95_ms") is not None)
                    events = [summary.get("candidate_events", {}), summary.get("opponent_events", {})]
                    timeouts = sum(value for side in events for event, value in side.items() if event.endswith("_timeout"))
                    forfeits = sum(side.get("bank_forfeit", 0) for side in events)
                    status.append(f"P95  •  {phases}  •  Timeouts {timeouts} · Bank forfeits {forfeits}")
            for model,report in run.telemetry.providers.items():
                entry=costs.setdefault(model,[0,0,0.])
                entry[0]+=report["attempts"]
                entry[1]+=report["metered"]
                entry[2]+=report["estimated"]
        providers=[]
        for label,key,prefix in (("Jev","TYPESAFE_API_KEY","jev"),("DeepSeek","DEEPSEEK_API_KEY","deepseek")):
            entries=[item for name,item in costs.items() if name.startswith(prefix)]
            configured="configured" if self.environment.get(key) else "key missing"
            if entries:
                provider_uses=sum(item[0] for item in entries)
                metered=sum(item[1] for item in entries)
                amount=sum(item[2] for item in entries)
                providers.append(f"{label} {provider_uses} calls · ${amount:.4f} estimated ({metered}/{provider_uses} metered)")
            else:
                providers.append(f"{label} {configured} · 0 calls")
        if GPT in costs:
            providers.append(f"ChatGPT OAuth {costs[GPT][0]} calls · subscription usage")
        status_widget.update("\n".join([*status,"   |   ".join(providers)]))

    def _write_log(self, log, group, style, line, *, match=""):
        match = match.casefold()
        message = Text(f"{group.capitalize()}   {line}", style=style)
        self.log_rows.append((match, message))
        if self.log_filter in match:
            log.write(message)

    @on(Input.Changed, "#log-match")
    def filter_log(self, event):
        self.log_filter = event.value.strip().casefold()
        log = self.query_one("#live-log", RichLog)
        log.clear()
        for match, message in self.log_rows:
            if self.log_filter in match:
                log.write(message)

    def action_clear_log(self):
        self.log_rows.clear()
        self.query_one("#live-log",RichLog).clear()

    def action_close(self):
        if self.closing:
            return
        self.closing=True
        for run in self.runs.values():
            if run.process.poll() is None:
                run.stop()
        def finish():
            self.cleanup()
            self.call_from_thread(self.exit)
        Thread(target=finish,daemon=True).start()

    def cleanup(self):
        for run in self.runs.values():
            if run.process.poll() is None:
                run.stop()
            if run.stopper:
                run.stopper.join(timeout=7)
            if run.reader:
                run.reader.join(timeout=1)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[1])
    cli.add_argument("--env-file",type=Path)
    cli.add_argument("--study", type=Path, help="Optional registered experiment folder to view")
    args=cli.parse_args()
    project=args.project.resolve()
    env_file=(args.env_file or project/".env").resolve()
    try:
        study = StudyProgress(args.study.resolve()) if args.study is not None else None
    except ValueError as error:
        cli.error(str(error))
    app=PokemonConsole(project,env_file,study=study)
    try:
        app.run()
    finally:
        app.cleanup()


if __name__=="__main__":
    main()
