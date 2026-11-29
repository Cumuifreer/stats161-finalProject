"""Textual console for starting and observing existing Pokémon runners."""
import argparse
import json
from pathlib import Path
from queue import Empty
from secrets import randbelow
import shutil
from threading import Thread

from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, RichLog, Select, Static, TabbedContent, TabPane

from .console_jobs import (
    BENCHMARK, CALIBRATION_LABELS, JEV_OPPONENTS, JEV_POKE, JEV_POKE_MAX_PAIRS,
    KEYS, NATIVE_PREVIEW_OPPONENTS, TESTING, benchmark_args, launch, read_env, run_folder, testing_args,
)
from .console_study import StudyProgress


def options(choices):
    return [(label,key) for key,label in choices.items()]


LOCAL_OPPONENTS={"tactical":"Tactical","joint":"Joint","heuristic":"Heuristic","random":"Random"}
EXTERNAL_OPPONENTS={"quicksilver-public":"Quicksilver offline","quicksilver-jev-native":"Quicksilver + Jev",
                    "ace-code":"Ace Trainer code","pivot":"Pivot"}
DEFAULT_PAIRS = "4"


class PokemonConsole(App):
    TITLE="Pokémon Agent"
    SUB_TITLE="Testing and local benchmarks"
    BINDINGS=[("ctrl+q","close","Stop and exit"),("ctrl+l","clear_log","Clear view")]
    CSS="""
    Screen { layout: vertical; }
    #status { height: auto; max-height: 8; color: $text; padding: 0 1; }
    TabbedContent { height: 1fr; }
    TabPane { padding: 0 1; height: 1fr; }
    .line { height: auto; min-height: 3; margin-bottom: 1; }
    .line Label { width: 15; color: $text-muted; padding-top: 1; }
    .line Select, .line Input { width: 1fr; }
    .buttons { height: 3; }
    Button { margin-right: 1; }
    #live-log { height: 1fr; border: round $primary; }
    .hint { color: $text-muted; height: auto; margin: 1 0; }
    #location { height: auto; color: $text-muted; }
    """

    def __init__(self,project,env_file,fixtures,*,launcher=launch,study=None):
        super().__init__()
        self.project=project
        self.env_file=env_file
        self.fixtures=fixtures
        self.launcher=launcher
        self.runs={}
        self.environment={}
        self.closing=False
        self.study = study
        self.study_rows = None

    def compose(self)->ComposeResult:
        yield Header()
        yield Static("",id="status",markup=False)
        with TabbedContent():
            with TabPane("Testing",id="testing-tab"):
                with VerticalScroll():
                    with Horizontal(classes="line"):
                        yield Label("Agent version")
                        yield Select(options(TESTING),value="full",allow_blank=False,id="testing-version")
                    with Horizontal(classes="line"):
                        yield Label("Match ID")
                        yield Input(placeholder="Optional • leave blank to watch Pokémon Testing",id="match-id")
                    with Horizontal(classes="buttons"):
                        yield Button("Start Testing",id="testing-start",variant="success")
                        yield Button("Stop",id="testing-stop",variant="error",disabled=True)
                    yield Static("The Testing dashboard assigns games. This console supervises the existing runner.",classes="hint")
            with TabPane("Benchmark",id="bench-tab"):
                with VerticalScroll():
                    with Horizontal(classes="line"):
                        yield Label("Agent")
                        yield Select(options(BENCHMARK),value="joint",allow_blank=False,id="bench-version")
                    with Horizontal(classes="line"):
                        yield Label("Opponent")
                        yield Select(options(LOCAL_OPPONENTS),value="tactical",allow_blank=False,id="bench-opponent")
                    with Horizontal(classes="line"):
                        yield Label("Card-pool pairs")
                        yield Input(value=DEFAULT_PAIRS,id="pairs",type="integer")
                    with Horizontal(classes="line"):
                        yield Label("Seed")
                        yield Input(placeholder="Fresh random seed",id="seed",type="integer")
                    with Horizontal(classes="buttons"):
                        yield Button("Run Benchmark",id="bench-start",variant="success")
                        yield Button("Stop",id="bench-stop",variant="error",disabled=True)
            with TabPane("Live log",id="log-tab"):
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

    def on_select_changed(self,event):
        if event.value != event.select.value:
            return
        if event.select.id=="bench-version":
            choices=EXTERNAL_OPPONENTS if event.value in ("champion","scout") else LOCAL_OPPONENTS
            if event.value == "champion":
                choices = choices | CALIBRATION_LABELS
            elif event.value == "native-preview":
                choices = NATIVE_PREVIEW_OPPONENTS
            select=self.query_one("#bench-opponent",Select)
            select.set_options(options(choices))
            select.value=next(iter(choices))
        if event.select.id == "bench-opponent" and event.value == JEV_POKE:
            pairs = next(iter(self.query("#pairs").results(Input)), None)
            if pairs is not None and pairs.value == DEFAULT_PAIRS:
                pairs.value = str(JEV_POKE_MAX_PAIRS)
        if event.select.id=="testing-version":
            self.refresh_runs()

    def on_button_pressed(self,event):
        group,action=event.button.id.split("-",1)
        if action=="stop":
            run=self.runs.get(group)
            if run:
                run.phase="Stopping"
                run.stop()
            return
        if group in self.runs and self.runs[group].process.poll() is None:
            return
        try:
            self.environment=read_env(self.env_file)
            env=self.environment.copy()
            folder=run_folder(self.project/"captures/console")
            version=self.query_one(f"#{group}-version",Select).value
            if group=="testing":
                if not env.get(KEYS[0]):
                    raise ValueError("Official Agent key is missing from your environment file")
                if version in ("full","flash","pro") and not env.get("DEEPSEEK_API_KEY"):
                    raise ValueError("DeepSeek API key is missing")
                if version == "full" and not env.get("TYPESAFE_API_KEY"):
                    raise ValueError("TypeSafe API key is missing")
                arguments=testing_args(version,self.query_one("#match-id",Input).value.strip())
                label=TESTING[version]
            else:
                pairs=int(self.query_one("#pairs",Input).value)
                seed=int(self.query_one("#seed",Input).value or 1+randbelow(536870910))
                opponent=self.query_one("#bench-opponent",Select).value
                key=env.get("TYPESAFE_API_KEY")
                if opponent in JEV_OPPONENTS and not key:
                    raise ValueError("TypeSafe API key is missing")
                for name in KEYS:
                    env.pop(name,None)
                if opponent in JEV_OPPONENTS:
                    env["TYPESAFE_API_KEY"]=key
                if not shutil.which("node",path=env.get("PATH")):
                    raise ValueError("Install Node.js to run the Showdown benchmark")
                arguments=benchmark_args(version,opponent,pairs,seed,folder,self.project,self.fixtures)
                if version == "native-preview" and opponent == "baseline70":
                    frozen = self.fixtures / "frozen70" / "pokemon_agent"
                    if not (frozen / "showdown.cjs").is_file():
                        raise ValueError(f"Frozen 70% benchmark fixture missing at {frozen}")
                    env["POKEMON_FROZEN_BASELINE_PACKAGE"] = str(frozen)
                label=BENCHMARK[version]
            run=self.launcher(self.project,folder,arguments,env,label)
            if group == "bench":
                run.model = {"scout": "Recurrent checkpoint found", "champion": "Frozen champion benchmark",
                             "native-preview": "CUDA batched Preview comparison"}.get(version, "Local policy")
            self.runs[group]=run
            self.query_one("#location",Static).update(str(folder))
            self.query_one(TabbedContent).active="log-tab"
        except (OSError,ValueError) as error:
            self.notify(str(error),severity="error")
        self.refresh_runs()

    def refresh_runs(self):
        try:
            log=self.query_one("#live-log",RichLog)
        except Exception:
            return
        status=[]
        costs={}
        for group in ("testing","bench"):
            run=self.runs.get(group)
            active=run is not None and run.process.poll() is None
            self.query_one(f"#{group}-start",Button).disabled=active or self.closing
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
                elif isinstance(structured,dict) and structured.get("console")=="testing":
                    run.phase=structured["state"]
                elif "Match finished" in line:
                    run.phase="Match finished"
                elif group=="bench" and ("completed" in line.lower() or " / 2" in line):
                    run.phase="Paired games running"
                log.write(f"{group.capitalize()}   {line}")
            run.telemetry.poll(run.folder)
            if not active:
                code=run.process.returncode
                run.phase="Stopped" if run.stopper else ("Completed" if code==0 else f"Exited ({code})")
            sites=run.telemetry.sites
            phase="  |  ".join(f"{seat} {p}"+(f" turn {turn}" if turn else "")+
                               (f" • {source}" if source else "") +
                               (f" • {elapsed:.0f} ms" if isinstance(elapsed, (float, int)) else "")
                               for seat,(p,turn,source,elapsed) in list(sites.items())[-3:])
            status.append(f"{group.capitalize()}  •  {run.phase}  •  {run.label}"+(f"  •  {phase}" if phase else ""))
            if group == "bench" and active and run.telemetry.completed_games:
                status.append(f"Benchmark  •  {run.telemetry.completed_games} completed games")
            if group=="testing":
                status.append(f"Model  •  {run.model}")
            elif run.telemetry.scout_decisions:
                status.append(f"Model  •  Recurrent scout used in {run.telemetry.scout_decisions} decisions")
            elif run.model:
                status.append(f"Model  •  {run.model}")
            if group == "bench" and not active and not run.stopper and run.process.returncode == 0 and (
                run.reader is None or not run.reader.is_alive()
            ):
                for name, wins, games, interval, method in run.telemetry.finish_benchmark(run.folder):
                    score = f"{wins}/{games} wins ({wins / games:.1%})"
                    scope = f"{name}  •  " if name else ""
                    limits = f"  •  95% {method} {interval[0]:.1%}–{interval[1]:.1%}" if interval else ""
                    status.append(f"{scope}{score}{limits}")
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
        self.query_one("#status",Static).update("\n".join([*status,"   |   ".join(providers)]))

    def action_clear_log(self):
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
    cli.add_argument("--fixtures",type=Path)
    cli.add_argument("--study", type=Path, help="Optional registered experiment folder to view")
    args=cli.parse_args()
    project=args.project.resolve()
    env_file=(args.env_file or project/".env").resolve()
    fixtures=(args.fixtures or project.parents[1]/"fixtures").resolve()
    try:
        study = StudyProgress(args.study.resolve()) if args.study is not None else None
    except ValueError as error:
        cli.error(str(error))
    app=PokemonConsole(project,env_file,fixtures,study=study)
    try:
        app.run()
    finally:
        app.cleanup()


if __name__=="__main__":
    main()
