"""Evaluate a locked frozen-versus-API comparison on fresh pools and multiple opponent lineages."""

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import cache
import json
from multiprocessing import get_context
from os import environ
from pathlib import Path
from random import Random
from time import perf_counter
from types import FunctionType, SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from .. import blind85, lab85, wide85
from ..console_jobs import calibration_args
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..paired_store85 import publish_json
from ..research_ai85 import ace_flash, study
from ..research_ai85.providers import FLASH, JEV, KEY_NAMES
from ..strength import summarize
from . import external_matches as external
from .terminal_gate_audit import digest


STUDY = Path("../../archive").resolve()
FIXTURES = STUDY.parent / "fixtures"
FROZEN = STUDY / "frozen-82.23"
ARCHIVE = FROZEN / "full-tested-archive.zip"
ARMS = ("frozen", "frozen-jev-deepseek")
ACE = "ace-deepseek-flash"
QUICKSILVER = lab85.QUICKSILVER_JEV
CHAMPIONS = external.champions_lab_opponent.NAMES[-1]
NIDOZO = external.nidozo_opponent.NAME
FAMILY = {
    QUICKSILVER: "Quicksilver", ACE: "Ace/Pivot", "ace-code": "Ace/Pivot",
    "pivot-pressure": "Ace/Pivot", CHAMPIONS: "Champions Lab", external.ABRA: "ABRA",
    external.EZPE: "EZPE", external.VGC_BENCH: "VGC-Bench", external.JEV_POKE: "Jev-Poke",
    NIDOZO: "Nidozo", external.ALPHAMON: "AlphaMon", "rotomai-bc-course": "RotomAI",
}
PRIMARY = tuple(name for name in FAMILY if name not in ("ace-code", "pivot-pressure", "rotomai-bc-course"))
REMOTE = {ACE: FLASH, NIDOZO: FLASH, QUICKSILVER: JEV, external.JEV_POKE: JEV}
CURRENT_HARNESS = {"blind85.py", "lab85.py", "quicksilver.py", "quicksilver80.py", "search.cjs",
                   "showdown.cjs", "strength.py", "strength85.py", "wide85.py"}


def opponent_args(name):
    args = SimpleNamespace(
        ace_trainer=FIXTURES / "strength-ace-b74574a", quicksilver=FIXTURES / "quicksilver-hok-public",
        teacher=Path("checkpoints/research-learn80/preview-outcome-v1"), deepseek=FLASH,
        battle_api_limit=64, last_api_turn=None, source=None, runtime=None, battle_source=None,
        parser_source=None, parser_runtime=None, jev_attempts_per_match=64, jev_reply_seconds=6.,
        alpha_device="cuda", alpha_rollouts=96, alpha_tokens=96, nidozo_deepseek=name == NIDOZO,
        opponent=name,
    )
    if name not in (ACE, "ace-code", "pivot-pressure", QUICKSILVER):
        options = iter(calibration_args(name, FIXTURES))
        for flag, value in zip(options, options, strict=True):
            field = flag[2:].replace("-", "_")
            if field in ("source", "runtime", "parser_source", "parser_runtime", "battle_source"):
                setattr(args, field, Path(value))
    return args


def freeze(cards, names, pairs, workers):
    manifest = read(STUDY / "manifest.json")["files"]
    if any(digest(path) != manifest[f"archive/frozen-82.23/{path.name}"]["sha256"]
           for path in (ARCHIVE, FROZEN / "project-archive.zip", FROZEN / "frozen.json")):
        raise ValueError("The frozen champion archive changed")
    spec = read(FROZEN / "frozen.json")
    with ZipFile(FROZEN / "project-archive.zip") as bundle:
        for name in bundle.namelist():
            if not name.startswith("agent/") or name.endswith("/"):
                continue
            path = Path(name.removeprefix("agent/"))
            live = path.read_bytes().replace(b"\r\n", b"\n")
            archived = bundle.read(name).replace(b"\r\n", b"\n")
            if archived != live and path.name not in CURRENT_HARNESS:
                raise ValueError(f"Frozen policy input changed: {path}")
    args = opponent_args(names[0])
    footprint = lab85.digests(args.ace_trainer, quicksilver=args.quicksilver)
    compared = read(FROZEN / "frozen.json")["quicksilver"]
    if footprint["external"]["quicksilver"] != compared:
        raise ValueError("The archived public Quicksilver fixture must remain pinned")
    sources = {}
    for name in names:
        args = opponent_args(name)
        if name not in (ACE, "ace-code", "pivot-pressure", QUICKSILVER):
            sources[name] = external.source_lock(args)
            if name == NIDOZO:
                sources[name].update(provider=FLASH, draft="DeepSeek over legal course draft picks",
                                     preview="DeepSeek with diverse course shortlist",
                                     battle="native Nidozo adviser scored shortlist, selected by DeepSeek")
        else:
            sources[name] = footprint["external"]
    inputs = (Path(__file__), Path(external.__file__), Path(study.__file__), Path(ace_flash.__file__),
              Path(external.jev_poke_opponent.__file__), Path(external.nidozo_opponent.__file__))
    return {"spec": spec["candidate"], "freeze_sha256": digest(FROZEN / "frozen.json"), "archive": digest(ARCHIVE),
            "sources": sources, "files": {str(p): digest(p) for p in inputs},
            "lineages": {name: FAMILY[name] for name in names}, "models": REMOTE,
            "candidate_models": {ARMS[0]: [], ARMS[1]: [JEV, FLASH]}, "arms": ARMS,
            "pairs": pairs, "workers": workers, "our_battle_request_limit": 64,
            "ace_per_game_limit": 64, "quicksilver_model_limit": 64, "jev_poke_model_limit": 64,
            "max_concurrent_alphamon_cuda": 2,
            "api_qualification": "Report and require 95% of paid-opponent games with an accepted decision. "
                                 "Retain all games, including timeouts and provider fallback."}


@cache
def frozen_plan():
    with ZipFile(ARCHIVE) as bundle:
        namespace = {"__name__": wide85.__name__, "__package__": wide85.__package__}
        source = bundle.read("agent/pokemon_agent/wide85.py")
        exec(compile(source, "frozen-82.23/pokemon_agent/wide85.py", "exec"), namespace)
    original = namespace["WideSearch85"]._plan
    live = wide85.WideSearch85._plan
    if original.__code__.co_freevars != ("__class__",) or live.__code__.co_freevars != ("__class__",):
        raise ValueError("Archived Battle planner no longer matches the public interface")
    return FunctionType(original.__code__, namespace, original.__name__, closure=live.__closure__)


def evaluate(root, name, cards, spec):
    args = opponent_args(name)
    arms = list(ARMS)
    Random(f"external-panel-order/{root}/{name}").shuffle(arms)
    records = {}
    started = perf_counter()
    with patch.object(wide85.WideSearch85, "_plan", frozen_plan()):
        for arm in arms:
            if name in (ACE, "ace-code", "pivot-pressure", QUICKSILVER):
                if name == ACE:
                    with patch.dict(environ, {"POKEMON_ACE_FLASH_ATTEMPTS": "64"}):
                        games, _ = ace_flash.evaluate(root, cards, args, spec, True, arm)
                elif name == QUICKSILVER:
                    original = lab85.QuicksilverOpponent
                    def native(checkout, translator, *, jev=None):
                        return original(checkout, translator, jev=(JEV, 64) if jev else None)
                    with patch.object(lab85, "QuicksilverOpponent", native):
                        games, _ = study.evaluate_arm(root, cards, name, args, arm, spec)
                else:
                    games, _ = study.evaluate_arm(root, cards, name, args, arm, spec)
            else:
                games, _ = external.measure(root, cards, args, spec, arm)
            if len(games) != 2 or {g["actor"] for g in games} != {"p1", "p2"}:
                raise ValueError("Both seats are required for every scored pool")
            for game in games:
                for call in (*game.get("opponent_api", ()), *game["candidate_api"]):
                    if call["outcome"] in {"HTTP 401", "HTTP 402", "HTTP 403", "HTTP 429"}:
                        raise RuntimeError(f"{call['model_requested']} unavailable: {call['outcome']}")
            records[arm] = games
    return {"name": name, "seed": root, "arms": records, "arm_order": arms, "seconds": perf_counter() - started}


def api_stats(games, side, model):
    rows = [[call for call in game.get(side, ()) if call["model_requested"] == model] for game in games]
    calls = [call for row in rows for call in row]
    accepted = lambda call: call.get("accepted", call.get("eligible", False))
    changes = lambda call: call.get("changed", call.get("nondefault", call.get("reordered", False)))
    return {"attempts": len(calls), "responses": sum(call["outcome"] == "response" for call in calls),
            "accepted": sum(map(accepted, calls)), "changed": sum(map(changes, calls)),
            "games_with_attempt": sum(bool(row) for row in rows),
            "games_with_accepted_decision": sum(any(map(accepted, row)) for row in rows),
            "phase_attempts": dict(Counter(c["phase"] for c in calls)),
            "phase_accepted": dict(Counter(c["phase"] for c in calls if accepted(c))),
            "provider_outcomes": dict(Counter(c["outcome"] for c in calls)),
            "tokens": {key: sum(call.get(key) or 0 for call in calls) for key in ("input_hit", "input_miss", "output")},
            "estimated_peak_usd": sum(call.get("peak_usd", 0.) for call in calls),
            "response_latency_p95_seconds": float(np.percentile([c["seconds"] for c in calls], 95)) if calls else None}


def run_pair(path, root, name, cards, spec):
    """Publish a completed pair from its worker, including when another worker fails."""
    row = evaluate(root, name, cards, spec)
    publish_json(path, row)
    return row


def report(names, roots, rows):
    rng = np.random.default_rng(118204)
    draws = rng.integers(0, len(roots), size=(12000, len(roots)))
    outcomes = np.empty((len(names), len(roots), len(ARMS)))
    out = {}
    for i, name in enumerate(names):
        sections = {}
        for j, arm in enumerate(ARMS):
            pairs = [rows[name, seed]["arms"][arm] for seed in roots]
            games = [game for pair in pairs for game in pair]
            outcomes[i, :, j] = [sum(g["actor"] == g["winner"] for g in pair) / 2 for pair in pairs]
            sections[arm] = summarize(pairs) | {
                "candidate_api": {model: api_stats(games, "candidate_api", model) for model in (JEV, FLASH)} if j else {},
                "opponent_api": api_stats(games, "opponent_api", REMOTE[name]) if name in REMOTE else None,
                "adapter_usage": dict(sum((Counter(game.get("external_policy", game.get("quicksilver", {})))
                                           for game in games), Counter())),
            }
            telemetry = sections[arm]["opponent_api"]
            sections[arm]["provider_qualified"] = telemetry is None or telemetry["games_with_accepted_decision"] >= .95*len(games)
        delta = np.diff(outcomes[i], axis=1)[:, 0]
        intervals = np.quantile(delta[draws].mean(-1), [.025, .975])
        out[name] = sections | {"lineage": FAMILY[name], "paired_delta": float(delta.mean()),
                                "paired_delta_bootstrap_95": intervals.tolist()}
    families = sorted({FAMILY[name] for name in names})
    representatives = [next(i for i, name in enumerate(names) if FAMILY[name] == family) for family in families]
    by_family = outcomes[representatives]
    common = by_family.mean(0)
    joint = common[draws].mean(1)
    contrast = np.diff(joint, axis=1)[:, 0]
    return {"opponents": out, "primary_per_family": [names[i] for i in representatives],
            "family_macro_rates": common.mean(0).tolist(), "family_macro_pool_ci95": np.quantile(joint, [.025, .975], axis=0).T.tolist(),
            "family_macro_paired_delta_ci95": np.quantile(contrast, [.025, .975]).tolist(),
            "games": 4*len(roots)*len(names), "arms": ARMS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, default=48)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--opponents", nargs="+", choices=FAMILY, default=list(PRIMARY))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.pairs < (1 if args.pilot else 24) or len(set(args.opponents)) != len(args.opponents):
        parser.error("Use distinct opponent configurations and a registered panel of at least 24 pools")
    study.configure_credentials([KEY_NAMES[JEV], KEY_NAMES[FLASH]])
    cards = read(CATALOG)
    lock = freeze(cards, args.opponents, args.pairs, args.workers)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    registered = args.output / "registration.json"
    run = {"pools": pools, "lock": lock, "opponents": args.opponents, "pilot": args.pilot}
    if registered.is_file():
        if read(registered) != json.loads(json.dumps(run)):
            raise ValueError("Run inputs differ from registration")
    else:
        for source in (Path("."), STUDY / "registry"):
            if not set(pools.values()).isdisjoint(blind85.used_pools(cards, source)):
                raise ValueError("The panel overlaps a prior local or archived card pool")
        save(registered, run)
    jobs = [(name, root) for name in args.opponents for root in roots]
    Random(f"external-panel-schedule/{args.seed}").shuffle(jobs)
    received = {}
    (args.output / "batches").mkdir(exist_ok=True)

    def filename(name, root):
        return args.output / "batches" / f"{name}-{root}.json"

    queue = deque(jobs)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        outstanding = {}

        def enqueue():
            for _ in range(len(queue)):
                name, root = queue.popleft()
                if filename(name, root).is_file():
                    received[name, root] = read(filename(name, root))
                elif (name == external.ALPHAMON
                      and sum(active == external.ALPHAMON for active, _ in outstanding.values()) >= 2):
                    queue.append((name, root))
                else:
                    job = executor.submit(run_pair, filename(name, root), root, name, cards, lock["spec"])
                    outstanding[job] = name, root
                    return

        for _ in range(args.workers):
            enqueue()
        while outstanding:
            completed, _ = wait(outstanding, return_when=FIRST_COMPLETED)
            for job in completed:
                name, root = outstanding.pop(job)
                try:
                    row = job.result()
                except Exception:
                    print("failed", name, root, flush=True)
                    raise
                received[name, root] = row
                print("complete", len(received), "/", len(jobs), name, root, flush=True)
            for _ in range(args.workers - len(outstanding)):
                enqueue()
    if freeze(cards, args.opponents, args.pairs, args.workers) != lock:
        raise ValueError("A locked input changed")
    save(args.output / "report.json", report(args.opponents, roots, received) |
         {"pools": pools, "elapsed_current_invocation_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
