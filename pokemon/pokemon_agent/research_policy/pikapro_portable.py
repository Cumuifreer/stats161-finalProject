"""Verify platform wheels and benchmark a CPU or accelerator checkpoint in local Showdown."""

import argparse
from collections import Counter, defaultdict
from email.parser import BytesParser
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import platform
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from ..blind85 import used_pools
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import PREVIEW, ident
from ..sim import SEATS, Showdown, fingerprint, play_game
from ..tactics import load_card_profiles
from . import pikapro_matches
from .pikapro_entities import ENTITY_MODELS, entity_model
from .pikapro_parity import UPSTREAM, WHEEL
from .pikapro_selfplay import PolicyValue, catalog_ids, shared_actions
from .terminal_gate_audit import digest


WHEELS = {
    "windows-amd64": ("win_amd64", WHEEL, "pikapro/_pikapro.pyd"),
    "macos-arm64": ("macosx_11_0_arm64", "f08c7253cc6ae6080abf4d92f58646bd427f6c0b78f0171d2b43d39729d820b6",
                    "pikapro/_pikapro.abi3.so"),
}
DIST_INFO = "pikapro-0.2.0.dist-info"


def wheel(source, key):
    tag, expected, binary = WHEELS[key]
    path = source / f"pikapro-0.2.0-cp310-abi3-{tag}.whl"
    if digest(path) != expected:
        raise ValueError(f"Wheel does not match the published SHA-256: {path}")
    with ZipFile(path) as archive:
        get = lambda name: BytesParser().parsebytes(archive.read(f"{DIST_INFO}/{name}"))
        headers, packaging = get("METADATA"), get("WHEEL")
        if (headers["Name"], headers["Version"], packaging["Tag"]) != ("pikapro", "0.2.0", f"cp310-abi3-{tag}"):
            raise ValueError("Unexpected platform wheel metadata")
        files = {name: sha256(archive.read(name)).hexdigest() for name in archive.namelist()
                 if name.startswith("pikapro/") and not name.endswith("/")}
    return {"file": str(path), "sha256": expected, "tag": packaging["Tag"], "license": headers["License-Expression"],
            "dependencies": headers.get_all("Requires-Dist"), "binary": binary, "files": files,
            "publisher_commit": UPSTREAM}


def machine_key():
    family = platform.system(), platform.machine().lower()
    if family in (("Windows", "amd64"), ("Windows", "x86_64")):
        return "windows-amd64"
    if family == ("Darwin", "arm64"):
        return "macos-arm64"
    raise ValueError(f"Select native Windows x64 or Apple Silicon CPython. Current machine {family}")


def native(source, runtime):
    artifact = wheel(source, machine_key())
    runtime = runtime.resolve(strict=True)
    for name, expected in artifact["files"].items():
        installed = (runtime / name).resolve(strict=True)
        if not installed.is_relative_to(runtime) or digest(installed) != expected:
            raise ValueError(f"Installed package differs from the verified wheel: {name}")
    sys.path.insert(0, str(runtime))
    try:
        package = import_module("pikapro")
        binding = import_module("pikapro._pikapro")
        rl = import_module("pikapro.rl")
    finally:
        sys.path.remove(str(runtime))
    if (Path(package.__file__).resolve() != runtime / "pikapro/__init__.py"
            or Path(binding.__file__).resolve() != runtime / artifact["binary"]
            or package.__version__ != "0.2.0" or package.ACTION_SPACE_VERSION != 1):
        raise RuntimeError("The imported bindings do not match the verified runtime")
    return package, rl, artifact


class Course(pikapro_matches.LearnedCourse):
    def __init__(self, *args, fixed_battle=None):
        super().__init__(*args)
        self.preview_model = self.model
        self.battle_model = self.model if fixed_battle is None else fixed_battle
        self.trace = []

    def choose_with_public_history(self, decision, seat, evidence):
        self.model = self.preview_model if decision.phase == PREVIEW else self.battle_model
        action = super().choose_with_public_history(decision, seat, evidence)
        self.trace.append((decision.phase, action))
        return action


def bench(args):
    if args.output.exists() or args.pairs < 1 or len(set(args.device)) != len(args.device):
        raise ValueError("Use a fresh output directory, distinct devices and positive paired pools")
    for device in args.device:
        if (device == "mps" and not torch.backends.mps.is_available()
                or device == "cuda" and not torch.cuda.is_available()):
            raise ValueError(f"{device} is unavailable on this host")
    torch.set_num_threads(1)
    pikapro, rl, artifact = native(args.source, args.runtime)
    cards = read(CATALOG)
    config = read(args.checkpoint.parent / "config.json")
    mode = config.get("rosters", "legacy")
    typing = config.get("typing", "legacy")
    if mode != "legacy" and fingerprint(catalog_ids(cards)) != config.get("catalog_ids_sha256"):
        raise ValueError("The checkpoint uses a different public roster vocabulary")
    if typing != "legacy" and fingerprint(pikapro_matches.action_vocabulary(cards)) != config.get("action_vocabulary_sha256"):
        raise ValueError("The checkpoint uses a different public action vocabulary")
    allowed = shared_actions(pikapro.ActionSpace("gen9vgc"))
    if allowed.tolist() != config["action_indices"]:
        raise ValueError("The runtime and checkpoint do not agree on legal action indices")
    paths = (Path(__file__), Path(pikapro_matches.__file__), args.checkpoint, args.checkpoint.parent / "config.json",
             Path("pokemon_agent/showdown.cjs"), Path("package-lock.json"))
    checkpoints = [args.checkpoint]
    if args.battle_checkpoint:
        checkpoints.append(args.battle_checkpoint)
        paths += (args.battle_checkpoint, args.battle_checkpoint.parent / "config.json")
    weights = []
    for path in checkpoints:
        meta = read(path.parent / "config.json")
        if any(meta.get(key) != config.get(key) for key in (
            "action_indices", "catalog_ids_sha256", "action_vocabulary_sha256"
        )) or (meta.get("rosters", "legacy"), meta.get("typing", "legacy")) != (mode, typing):
            raise ValueError("Preview and Battle must agree on the input and legal action space")
        factory = PolicyValue
        if meta.get("architecture") in ENTITY_MODELS:
            factory = entity_model(meta["architecture"])
            paths += (Path(__file__).with_name("pikapro_entities.py"),)
        weights.append((factory, meta["network"], torch.load(path, weights_only=True, map_location="cpu")))
    profiles = load_card_profiles(cards, with_sets=True)
    indexed = {ident(card["species"]): card for card in cards}
    roots = range(args.seed, args.seed + args.pairs)
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != args.pairs or any(
        not used_pools(cards, root).isdisjoint(pools.values()) for root in (Path("."), *args.prior_workspace)
    ):
        raise ValueError("Use unregistered development pools")
    lock = {str(path): digest(path) for path in paths}
    save(args.output / "registration.json", {"pools": pools, "inputs": lock, "wheel_sha256": artifact["sha256"],
         "host": machine_key(), "device": args.device, "opponent": args.opponent,
         "fixed_battle": str(args.battle_checkpoint) if args.battle_checkpoint else None, "api_attempts": 0})
    rows, report = {}, {}
    start = perf_counter()
    with Showdown() as engine:
        for device in args.device:
            models = []
            for factory, network, state in weights:
                model = factory(**network)
                model.load_state_dict(state)
                models.append(model.to(device).eval())
            preview, battle = models[0], models[-1]
            matches, times, metrics, clock = [], defaultdict(list), Counter(), Counter()
            for root in roots:
                games = []
                for seat in SEATS:
                    policy = Course(rl, preview, allowed, indexed, profiles, device, mode, typing, fixed_battle=battle)
                    opponent = pikapro_matches.teacher_policy(profiles, args.opponent)
                    policies = {s: policy if s == seat else opponent for s in SEATS}
                    samples = defaultdict(list)
                    winner = play_game(engine, cards, policies, root, samples)
                    metrics.update(policy.metrics)
                    clock.update(event for phases in samples.values() for _, _, event in phases if event)
                    for phase, elapsed, _ in samples[seat]:
                        times[phase].append(elapsed)
                    games.append({"actor": seat, "winner": winner, "trace_sha256": fingerprint(policy.trace)})
                matches.append(games)
            rows[device] = matches
            wins = [sum(g["actor"] == g["winner"] for g in pair) for pair in matches]
            report[device] = dict(wins=sum(wins), games=2 * len(matches), paired95=mean_ci([w / 2 for w in wins]),
                                  p95_ms={phase: float(np.quantile(t, .95)) for phase, t in times.items()},
                                  model=dict(metrics), clock_events=dict(clock))
    agree = {}
    reference = rows[args.device[0]]
    for device, cases in rows.items():
        agree[device] = sum(a["trace_sha256"] == b["trace_sha256"]
                            for left, right in zip(reference, cases, strict=True)
                            for a, b in zip(left, right, strict=True))
    if lock != {str(path): digest(path) for path in paths}:
        raise RuntimeError("Registered inputs changed during the portability benchmark")
    save(args.output / "report.json", {"report": report, "records": rows, "trace_agreement_vs_first_device": agree,
         "seconds": perf_counter() - start, "torch": str(torch.__version__)})
    print(report, agree, flush=True)


def inspect(args):
    artifacts = {key: wheel(args.source, key) for key in WHEELS}
    [win, mac] = [{name: value for name, value in item["files"].items() if name.endswith((".py", ".pyi", "py.typed"))}
                  for item in artifacts.values()]
    deltas = {name: [win.get(name), mac.get(name)] for name in set(win) | set(mac) if win.get(name) != mac.get(name)}
    save(args.output, {"wheels": artifacts, "shared_python_files": len(win.keys() & mac.keys()),
                       "python_surface_differences": deltas, "scope": "static wheel review"})
    print(f"Common Python interface files: {len(win.keys() & mac.keys())}; differing files: {len(deltas)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    review, run = sub.add_parser("inspect"), sub.add_parser("bench")
    for subparser in (review, run):
        subparser.add_argument("--source", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
    for name in ("runtime", "checkpoint"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--battle-checkpoint", type=Path, help="Use checkpoint only for Preview and this model for Battle")
    run.add_argument("--device", choices=("cpu", "cuda", "mps"), action="append", required=True)
    run.add_argument("--opponent", choices=("joint", "forecast-replies"), default="forecast-replies")
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--pairs", type=int, default=8)
    run.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    (inspect if args.command == "inspect" else bench)(args)
