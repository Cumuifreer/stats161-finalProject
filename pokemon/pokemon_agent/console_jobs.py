"""Local process supervision and read-only telemetry for the Pokémon console."""
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Queue
import re
import shutil
import signal
import subprocess
import sys
from threading import Thread
from uuid import uuid4

import psutil

from .battle_log import log_lines
from .chatgpt_oauth import MODEL as GPT
from .paired_stats import exact_cluster_interval


RELEASE_LABEL = "Full champion release (Jev + DeepSeek Flash)"
GPT_LABEL = f"Champion search + {GPT} (ChatGPT OAuth)"
QUICKSILVER_JEV = "quicksilver-jev-native"
QUICKSILVER_JEV_LABEL = "Public Quicksilver + native Jev 1.14.0"
TESTING = {"full": RELEASE_LABEL, "frozen": "Research: Frozen roster + Joint",
           "heuristic": "Baseline: Heuristic", "flash": "Baseline: DeepSeek Flash only",
           "pro": "Baseline: DeepSeek Pro only", "gpt": GPT_LABEL}
BENCHMARK = {"full": RELEASE_LABEL, "joint": "Joint", "tactical": "Tactical",
             "champion": "Research: Frozen 82.23% offline baseline",
             "scout": "Research: Frozen baseline + recurrent scout"}
if os.name == "nt":
    BENCHMARK["native-preview"] = "Frozen vs batched Preview (CUDA research)"
CALIBRATION = "poke-env-simple-adapted"
VGC_BENCH = "vgc-bench-bc-course"
CHAMPTEAMS = "champteams-arena-course"
CHAMPIONS_FAST = "champions-lab-fast-course"
CHAMPIONS_SEARCH = "champions-lab-search-course"
EZPE = "ezpe-score-course"
ROTOM_BC = "rotomai-bc-course"
ROTOM_AWR = "rotomai-awr-course"
SHOWDOWN_BRAIN = "showdown-brain-doubles-course"
ABRA = "abra-doduo-course"
NATIVE_PREVIEW_OPPONENTS = {
    "baseline70": "Frozen 70% baseline",
    "quicksilver-public": "Quicksilver offline",
    ABRA: "ABRA DODUO (course)",
    CHAMPIONS_SEARCH: "Champions Lab Search (course)",
    "ace-code": "Ace Trainer code",
    "pivot-pressure": "Pivot pressure",
}
CHOMP = "abra-chomp-v1-doduo-course"
NIDOZO = "nidozo-native-adviser-course"
ALPHAMON = "alphamon-reconstructed-course"
JEV_POKE = "jev-poke-typesafe-course"
JEV_POKE_MAX_PAIRS = 3
CALIBRATION_LABELS = {
    CALIBRATION: "poke-env adaptation",
    VGC_BENCH: "VGC-Bench BC (course)",
    CHAMPTEAMS: "ChampTeams Arena (course)",
    CHAMPIONS_FAST: "Champions Lab Fast (course)",
    CHAMPIONS_SEARCH: "Champions Lab Search (course)",
    EZPE: "EZPE risk scorer (course)",
    ROTOM_BC: "RotomAI BC (course)",
    ROTOM_AWR: "RotomAI AWR (course)",
    ABRA: "ABRA DODUO (course)",
    CHOMP: "ABRA CHOMP + DODUO (course)",
    NIDOZO: "Nidozo adviser (calibration)",
    ALPHAMON: "AlphaMon (reconstructed, CPU)",
    JEV_POKE: "Jev-Poke (TypeSafe, 2–3 pairs)",
}
if os.name == "nt":
    CALIBRATION_LABELS[SHOWDOWN_BRAIN] = "Showdown Brain doubles (course)"
RATES = {"jev-1.14.0": (.042,.042,0.), "deepseek-flash": (.006,.30,1.20), "deepseek-v4-pro": (.044,1.32,3.96)}
SECRET = re.compile(r"(?i)\b(?:Bearer\s+[\w.-]{16,}|apikey_[\w-]{22,}|sk-[\w-]{16,}|eak_live_[\w-]{16,})")
KEYS = ("ALTRUAGENT_OFFICIAL_AGENT_KEY","DEEPSEEK_API_KEY","TYPESAFE_API_KEY","OPENAI_API_KEY")


def read_env(path):
    from dotenv import dotenv_values

    values = {name:value for name,value in dotenv_values(path).items() if value is not None} if path.is_file() else {}
    return os.environ.copy() | {k:v for k,v in values.items() if k not in os.environ}


def testing_args(version, match_id):
    if version not in TESTING:
        raise ValueError("Select a Testing version")
    if match_id and not re.fullmatch(r"[A-Za-z0-9_-]{1,120}",match_id):
        raise ValueError("Use the match ID shown by the Testing dashboard")
    return ["-m","pokemon_agent.console_worker","--variant",version,
            *(["--match-id",match_id] if match_id else [])]


def _check_benchmark_inputs(pairs, seed):
    if not 1 <= pairs <= 128 or not 1 <= seed <= 536870911:
        raise ValueError("Pairs must be 1–128 and seed 1–536870911")


def release_benchmark_args(pairs, seed, folder, *, chatgpt=False):
    _check_benchmark_inputs(pairs, seed)
    return ["-m", "pokemon_agent.release_bench", "--seed", str(seed), "--pairs", str(pairs),
            "--output", str(folder / "results"), *(["--chatgpt"] if chatgpt else [])]


def benchmark_args(version, opponent, pairs, seed, folder, project, fixtures):
    if version == "full":
        if opponent != QUICKSILVER_JEV:
            raise ValueError("Select public Quicksilver with native Jev for the full release")
        return release_benchmark_args(pairs, seed, folder)
    _check_benchmark_inputs(pairs, seed)
    if version in ("joint","tactical"):
        if opponent not in ("tactical","joint","heuristic","random"):
            raise ValueError("Choose a local CLI opponent for this Agent")
        return ["-m","pokemon_agent","bench","--left",version,"--right",opponent,"--pairs",str(pairs),
                "--seed",str(seed),"--pair-results"]
    accepted = {"quicksilver-public", QUICKSILVER_JEV, "ace-code", "pivot"}
    if version == "champion":
        accepted.update(CALIBRATION_LABELS)
    if version == "native-preview":
        accepted = NATIVE_PREVIEW_OPPONENTS
    if version not in BENCHMARK or opponent not in accepted:
        raise ValueError("Choose an external research opponent for this Agent")
    if opponent == QUICKSILVER_JEV and pairs > 8:
        raise ValueError("The console Jev pilot supports up to eight paired pools per run")
    if opponent == JEV_POKE and not 2 <= pairs <= JEV_POKE_MAX_PAIRS:
        raise ValueError("Jev-Poke supports 2–3 paired pools at eight attempts per game")
    ace, quicksilver = fixtures/"strength-ace-b74574a", fixtures/"quicksilver-hok-public"
    for required in (ace/"agent/agent.py",quicksilver/"pokemon/sim/node_modules/@pkmn/sim/package.json"):
        if not required.is_file():
            raise ValueError(f"External fixture missing at {required}")
    tail = ["--lineup-net","checkpoints/research-learn80/preview-outcome-v1",
            "--ace-trainer",str(ace),"--quicksilver",str(quicksilver),"--opponents",opponent,
            "--pairs",str(pairs),"--seed",str(seed),"--workers",str(min(pairs,8)),
            "--output",str(folder/"results")]
    registry = fixtures.parent/"archive/registry"
    if version == "native-preview":
        source, runtime = fixtures / "pikapro-0.2.0-review", fixtures.parent / "runtime-pikapro-0.2.0"
        for dependency in (source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl", runtime / "pikapro/_pikapro.pyd"):
            if not dependency.is_file():
                raise ValueError(f"Preview runtime fixture missing at {dependency}")
        adapter = []
        if opponent in (ABRA, CHAMPIONS_SEARCH):
            rename = {"--source": "--abra-source"} if opponent == ABRA else {
                "--source": "--lab-source", "--runtime": "--lab-runtime"}
            adapter = [rename.get(value, value) for value in calibration_args(opponent, fixtures)]
        return ["-m", "pokemon_agent.research_policy.reply_guard_fixed_setup",
                "--native-preview", "--native-preview-backend", "batch", "--native-preview-device", "cuda",
                "--source", str(source), "--runtime", str(runtime), *adapter, *tail[2:],
                *(["--prior-workspace", str(registry)] if registry.exists() else [])]
    if opponent in CALIBRATION_LABELS:
        if pairs < 2:
            raise ValueError("The external calibration needs at least two paired pools")
        adapter = calibration_args(opponent, fixtures)
        workers = 1 if opponent == ALPHAMON else min(pairs, 8)
        return ["-m", "pokemon_agent.research_policy.external_matches",
                "--opponent", opponent, *adapter,
                "--ace-trainer", str(ace), "--quicksilver", str(quicksilver),
                "--pairs", str(pairs), "--seed", str(seed), "--workers", str(workers),
                "--output", str(folder / "results"),
                *(["--prior-workspace", str(registry)] if registry.exists() else [])]
    if registry.exists():
        tail.extend(("--prior-workspace",str(registry)))
    if version=="champion":
        tail.extend(("--candidate","checkpoints/research80/draft-bundles-candidate.json"))
        return ["-m","pokemon_agent.research_learn80.draft_matches",*tail]
    tail[0] = "--lineup"
    model = project/"checkpoints/policy-lab/recurrent-search-v1"
    if not all((model / name).is_file() for name in ("state_dict.pt", "config.json")):
        raise ValueError("Recurrent scout checkpoint missing")
    return ["-m","pokemon_agent.research_policy.scout_matches","--scout-net",str(model),
            "--arms","frozen","scout",*tail]


def calibration_args(opponent, fixtures):
    fixture_opponent = CHAMPIONS_FAST if opponent == CHAMPIONS_SEARCH else opponent
    directory, source_files, runtime_name, runtime_file = {
        CALIBRATION: ("poke-env-bab3673-source", ("baselines.py", "LICENSE"), None, None),
        VGC_BENCH: ("vgc-bench-d79f953-review", ("bc-100.zip",), "runtime-vgc-parser", "manifest.json"),
        CHAMPTEAMS: ("champteams-17af6f0-review", ("champteams-source.zip",), "runtime-champteams-arena", "manifest.json"),
        CHAMPIONS_FAST: ("champions-lab-09d5998-review", ("LICENSE", "calc-0.12.0.tgz", "src/engine/policy/search.ts"),
                         "runtime-champions-lab-09d5998", "calc/dist/index.js"),
        EZPE: ("ezpe-21ca1f0-review", ("ezpe-source.zip",), "runtime-ezpe-v1", "manifest.json"),
        ROTOM_BC: ("rotomai-3cdc430-review", ("rotomai-source.zip", "doubles_bc_vgc_v2.pt"),
                   "runtime-rotomai-v2", "_rotomai/LICENSE"),
        ROTOM_AWR: ("rotomai-3cdc430-review", ("rotomai-source.zip", "doubles_offrl_vgc_v2.pt"),
                    "runtime-rotomai-v2", "_rotomai/LICENSE"),
        SHOWDOWN_BRAIN: ("showdown-brain-a8b4e1a-review", ("source.zip", "lightgbm-4.6.0-py3-none-win_amd64.whl"),
                         "runtime-showdown-brain-v3", "models/v_model_doubles.txt"),
        ABRA: ("abra-cc54b90-review", ("solver/mag/model/mag-v1.json", "solver/mag/model/doduo-v1.json",
                                    "solver/prior/model/freq-v0.json"), None, None),
        CHOMP: ("abra-chomp-cc54b90-review", ("solver/chomp/v1/model/chomp1.json", "solver/chomp/v1/chomp1.js",
                                            "solver/slowking/matrix.js", "LICENSE"), None, None),
        NIDOZO: ("nidozo-37db7db-review", ("src/nidozo/battle/heuristics/doubles.py", "LICENSE"), None, None),
        ALPHAMON: ("alphamon-91ca575-review", ("release-era-source.zip", "alphamon_finetuned__best.pt",
                    "historical-pokedex-before-flox.ts", "historical-moves.ts", "historical-abilities.ts",
                    "historical-items.ts", "historical-typechart.ts"), None, None),
        JEV_POKE: ("jev-poke-9dd680a-review", ("jev-poke-source.zip",),
                   "runtime-jev-poke-9dd680a", "manifest.json"),
    }[fixture_opponent]
    source = fixtures / directory
    required = [source / name for name in source_files]
    args = ["--source", str(required[0] if opponent == JEV_POKE else source)]
    if opponent == JEV_POKE:
        args.extend(("--jev-attempts-per-match", "8"))
    if opponent == ALPHAMON:
        args.extend(("--alpha-device", "cpu", "--alpha-rollouts", "16", "--alpha-tokens", "32"))
    if opponent == CHOMP:
        battle_args = calibration_args(ABRA, fixtures)
        args.extend(("--battle-source", battle_args[1], *battle_args[2:]))
    if opponent == NIDOZO:
        args.extend(("--runtime", str(fixtures.parent / "runtime-nidozo-37db7db")))
    if runtime_name:
        runtime = fixtures.parent / runtime_name
        required.append(runtime / runtime_file)
        args.extend(("--runtime", str(runtime)))
    if opponent in (ROTOM_BC, ROTOM_AWR, SHOWDOWN_BRAIN, ABRA, NIDOZO):
        parser_source, parser_runtime = fixtures / "vgc-bench-d79f953-review", fixtures.parent / "runtime-vgc-parser"
        required.extend((parser_source / "poke-env-379a046-source.zip", parser_runtime / "manifest.json"))
        args.extend(("--parser-source", str(parser_source), "--parser-runtime", str(parser_runtime)))
    for file in required:
        if not file.is_file():
            raise ValueError(f"Reviewed external fixture missing at {file}")
    return args


class Telemetry:
    def __init__(self, *, batch_usage=True):
        self.offsets = {}
        self.seen_batches = set()
        self.providers = {}
        self.sites = {}
        self.completed_games = 0
        self.benchmark = None
        self.release_summary = {}
        self.batch_usage = batch_usage
        self.battle_turns = {}

    def tail(self,path):
        try:
            with path.open("rb") as reader:
                reader.seek(self.offsets.get(path,0))
                while blob := reader.readline():
                    if not blob.endswith(b"\n"):
                        break
                    self.offsets[path] = reader.tell()
                    try:
                        item=json.loads(blob)
                        if isinstance(item,dict):
                            yield item
                    except (UnicodeError,ValueError):
                        continue
        except OSError:
            return

    def usage(self,event):
        model=event.get("model_requested")
        if (model not in RATES and model != GPT) or event.get("replayed"):
            return
        combined=self.providers.setdefault(model,{"attempts":0,"metered":0,"success":0,"usd":0.0,"estimated":0.0})
        combined["attempts"]+=1
        combined["success"]+=event.get("outcome")=="response"
        if model == GPT:
            combined["metered"] += "output" in event
            return
        try:
            numbers=[int(event[key]) for key in ("input_hit","input_miss","output")]
            price=sum(count*rate for count,rate in zip(numbers,RATES[model],strict=True))/1e6
            utc=datetime.fromisoformat(event["utc"])
        except (KeyError,TypeError,ValueError):
            return
        combined["metered"]+=1
        combined["usd"]+=price
        peak=utc.weekday()<5 and (1<=utc.hour<4 or 6<=utc.hour<10)
        combined["estimated"]+=price if model.startswith("jev") or peak else .5*price

    def _games(self,value):
        if isinstance(value,list):
            for item in value:
                yield from self._games(item)
        elif isinstance(value,dict):
            if "actor" in value and "winner" in value:
                yield value
            else:
                for item in value.values():
                    yield from self._games(item)

    def poll(self,folder):
        display = []

        def show(path, row):
            match = str(row.get("match") or path.stem)
            if "/" not in match:
                match = match[:8]
            lines, turn = log_lines(row, match, self.battle_turns.get(path))
            self.battle_turns[path] = turn
            display.extend(lines)

        for entry in self.tail(folder/"api-usage.jsonl"):
            self.usage(entry)
        for path in (folder/"decisions").rglob("*.jsonl"):
            for row in self.tail(path):
                show(path, row)
                decision=row.get("decision") or {}
                position=row.get("seat",path.stem[:8])
                phase=row.get("decision_phase") or decision.get("phase")
                if phase:
                    turn=row.get("turn",decision.get("observation",{}).get("turn"))
                    source = row.get("source")
                    if row.get("accepted") is False:
                        source = f"{source} · {row.get('error_code') or 'submission rejected'}"
                    self.sites.pop(str(position), None)
                    self.sites[str(position)]=(phase,turn,source,row.get("elapsed_ms",row.get("decision_ms")))
        for path in (folder/"results"/"battle").glob("*.jsonl"):
            for row in self.tail(path):
                show(path, row)
        for path in (*((folder/"results"/"batches").glob("*.json")), *((folder/"results"/"matches").glob("batch-*.json"))):
            if path in self.seen_batches:
                continue
            try:
                batch=json.loads(path.read_text("utf8"))
            except (OSError,ValueError):
                continue
            self.seen_batches.add(path)
            for game in self._games(batch):
                self.completed_games += 1
                if self.batch_usage:
                    for field in ("opponent_api","candidate_api","tactical_advice_api","strategy_api"):
                        for event in game.get(field,[]):
                            self.usage(event)
        return display

    def finish_benchmark(self, folder):
        if self.benchmark is not None:
            return self.benchmark
        matches = folder / "results" / "matches.json"
        rows = []
        try:
            if matches.is_file():
                report = json.loads(matches.read_text("utf8"))
                metrics = report.get("report", {})
                rows = list(self._benchmark_rows(metrics))
                self.release_summary = metrics.get(QUICKSILVER_JEV, {})
            else:
                log = (folder / "run.log").read_text("utf8")
                starts = list(re.finditer(r"(?m)^\{$", log))
                if starts:
                    report, _ = json.JSONDecoder().raw_decode(log[starts[-1].start():])
                    pairs = report["completed_pairs"]
                    left = report["agents"][0] | {"games": 2 * pairs}
                    seats = report.get("paired_scores", {})
                    if len(seats) == pairs and all(len(pair) == 2 for pair in seats.values()):
                        left["exact_cluster_95"] = exact_cluster_interval([pair.count(1) for pair in seats.values()])
                    rows = list(self._benchmark_rows({"": left}))
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
            pass
        self.benchmark = rows
        return rows

    def _benchmark_rows(self, report, label=""):
        if not isinstance(report, dict):
            return
        wins, games = report.get("wins"), report.get("games")
        if type(wins) is int and type(games) is int and 0 <= wins <= games and games > 0:
            formats = (("exact_cluster_95", "exact cluster"), ("paired_bootstrap_95", "paired bootstrap"),
                       ("win_rate_ci95", "paired bootstrap"))
            for key, method in formats:
                ci = report.get(key)
                if (isinstance(ci, list) and len(ci) == 2 and all(type(x) in (int, float) for x in ci)
                        and 0 <= ci[0] <= ci[1] <= 1):
                    yield label, wins, games, ci, method
                    return
            yield label, wins, games, None, None
            return
        for name, row in report.items():
            yield from self._benchmark_rows(row, f"{label} · {name}" if label else name)


@dataclass
class Run:
    process: subprocess.Popen
    folder: Path
    log: Queue
    label: str
    phase: str = "Starting"
    model: str = "Waiting for worker"
    telemetry: Telemetry = field(default_factory=Telemetry)
    stopper: Thread | None = None
    reader: Thread | None = None

    def stop(self):
        if self.stopper is None:
            self.stopper=Thread(target=stop_tree,args=(self.process,),daemon=True)
            self.stopper.start()


def stop_tree(process):
    try:
        descendants=psutil.Process(process.pid).children(recursive=True)
    except (psutil.NoSuchProcess,psutil.AccessDenied):
        descendants=[]
    if process.poll() is None:
        try:
            if os.name=="nt":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(process.pid,signal.SIGINT)
            process.wait(timeout=4)
        except (OSError,subprocess.TimeoutExpired):
            if process.poll() is None:
                process.kill()
    for child in descendants:
        try:
            if child.is_running():
                child.kill()
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            continue
    psutil.wait_procs(descendants,timeout=2)


def run_folder(root):
    return root / (datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid4().hex[:8])


def launch(project,folder,arguments,environment,label):
    folder.mkdir(parents=True,exist_ok=False)
    environment = environment | {
        "PYTHONUNBUFFERED":"1","PYTHONUTF8":"1","POKEMON_CAPTURE_DIR":str(folder/"decisions"),
        "POKEMON_CONSOLE_USAGE_FILE":str(folder/"api-usage.jsonl")}
    command=[sys.executable,"-B",*arguments]
    windows = {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=="nt" else {"start_new_session":True}
    mask = tuple(environment[k] for k in KEYS if len(environment.get(k,""))>=12)
    process=subprocess.Popen(command,cwd=project,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL,text=True,encoding="utf8",errors="replace",**windows)
    telemetry = Telemetry(batch_usage=arguments[:2] != ["-m", "pokemon_agent.release_bench"])
    run=Run(process,folder,Queue(maxsize=2048),label,telemetry=telemetry)
    (folder/"run.json").write_text(json.dumps({"command":command,"label":label},indent=2)+"\n",encoding="utf8")

    def reader():
        try:
            with (folder/"run.log").open("w",encoding="utf8",buffering=1) as output, process.stdout:
                for line in process.stdout:
                    for secret in mask:
                        line=line.replace(secret,"[redacted]")
                    line=SECRET.sub("[redacted]",line.rstrip())
                    output.write(line+"\n")
                    if not run.log.full():
                        run.log.put_nowait(line)
        finally:
            process.wait()

    run.reader=Thread(target=reader,daemon=True)
    run.reader.start()
    return run
