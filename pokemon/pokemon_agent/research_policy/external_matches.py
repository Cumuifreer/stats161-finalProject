"""Run reviewed external policy adaptations in the complete local Draft format."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from functools import cache
from hashlib import sha256
from multiprocessing import get_context
from os import getenv
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .. import blind85, lab85, quicksilver80
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, DRAFT, ident
from ..policy import heuristic
from ..research_ai85 import study
from ..research_ai85.providers import FLASH, JEV, Service
from ..strength import summarize
from ..tactics import SPREAD, _effectiveness, _stat, _types, load_dex, tactical
from .abra_opponent import ABRA, AbraCourse, AbraEngine, fingerprints as abra_fingerprints
from . import abra_chomp
from . import nidozo_opponent
from . import champions_lab_opponent
from . import alphamon_opponent, champteams_opponent, ezpe_opponent, jev_poke_opponent, rotomai_opponent, showdown_brain_opponent
from . import vgc_bench_checkpoint, vgc_bench_observation, vgc_bench_opponent
from .champteams_opponent import ArenaEngine, ChampTeamsCourse
from .vgc_bench_opponent import VgcBenchCourse


POKE_ENV = "poke-env-simple-adapted"
VGC_BENCH = "vgc-bench-bc-course"
CHAMPTEAMS = "champteams-arena-course"
EZPE = ezpe_opponent.CALIBRATION
SHOWDOWN_BRAIN = showdown_brain_opponent.NAME
JEV_POKE = "jev-poke-typesafe-course"
ALPHAMON = "alphamon-reconstructed-course"
CHOMP = "abra-chomp-v1-doduo-course"
ROTOM = {f"rotomai-{arm}-course": arm for arm in rotomai_opponent.WEIGHTS}
SOURCE = "bab3673909666f68814a239dfa2a957c1f5c07aa"
SOURCE_FILES = {
    "baselines.py": "8e5812fa9bbb879aaeec32c706f3eee9bd8bf7de0ae102eff0be3d1c0f6a8e85",
    "LICENSE": "77f2c617cce3d49b9657859f38af0f8538f57ed1f0790094346b2534f6cb4f3b",
}


class PokeEnvSimpleAdapted:
    """Type-matchup switch gates and per-slot damage estimates in a legal joint menu.

    The baseline uses the public poke-env SimpleHeuristicsPlayer design as a
    reference. Local Draft and Preview policies supply the missing course stages.
    """

    def __init__(self, profiles):
        self.dex = load_dex()
        self.profiles = profiles

    def matchup(self, own, foe):
        dex = self.dex
        pressure = max((_effectiveness(kind, foe, dex) for kind in _types(own, dex)), default=1)
        exposure = max((_effectiveness(kind, own, dex) for kind in _types(foe, dex)), default=1)
        faster = _stat(own, "spe", dex) - _stat(foe, "spe", dex)
        pace = .1 * ((faster > 0) - (faster < 0))
        return pressure - exposure + pace + .4 * (own.get("hp", 1.) - foe.get("hp", 1.))

    def __call__(self, decision):
        if decision.phase == DRAFT:
            return heuristic(decision)
        if decision.phase != BATTLE:
            return tactical(decision, card_profiles=self.profiles)

        board = decision.observation
        dex = self.dex
        foes = {i: mon for i, mon in enumerate(board["opponents"], 1) if mon and not mon.get("fainted")}
        reserves = board.get("reserves", {})

        @cache
        def slot_score(index, kind, move, target, species):
            own = board["active"][index]
            if kind == "pass":
                return 0., 0.
            if kind == "switch":
                name = ident(species)
                reserve = {"species": name, **reserves.get(name, {})}
                best = max((self.matchup(reserve, foe) for foe in foes.values()), default=0.)
                boosts = own.get("boosts", {}) if own else {}
                penalty = any(boosts.get(stat, 0) <= -3 for stat in ("def", "spd", "atk", "spa"))
                bad_matchup = any(self.matchup(own, foe) < -2 for foe in foes.values()) if own else True
                preferred = not own or own.get("fainted") or (best > 0 and (penalty or bad_matchup))
                return (1. if preferred else -1.), best

            info = decision.move_info[index].get(move, {})
            details = dex["moves"].get(move, {})
            power = info.get("base_power") or 0.
            move_type = details.get("type", "")
            accuracy = info.get("accuracy")
            accuracy = accuracy if accuracy is not None else 1.
            if target < 0:
                return 0., -power
            if not power or not own or not foes:
                return 0., 0.
            physical = info.get("category") == "physical"
            atk, defense = ("atk", "def") if physical else ("spa", "spd")
            hits = details.get("multihit", 1)
            average_hits = sum(hits) / len(hits) if isinstance(hits, list) else hits
            targets = [foes[target]] if target in foes else list(foes.values()) if target == 0 else []
            scores = [power * _stat(own, atk, dex) / _stat(foe, defense, dex)
                      * _effectiveness(move_type, foe, dex, move) for foe in targets]
            spread = 1.5 if len(foes) == 2 and info.get("target") in SPREAD else 1.
            stab = 1.5 if move_type in _types(own, dex) else 1.
            return 0., max(scores, default=-power) * accuracy * average_hits * spread * stab

        def joint_score(action):
            scores = [slot_score(i, slot["type"], slot.get("move_id"), slot.get("target"), slot.get("species"))
                      for i, slot in enumerate((action["slot_0"], action["slot_1"]))]
            return tuple(map(sum, zip(*scores, strict=True)))

        return max(decision.actions, key=joint_score)


def measure(root, cards, args, spec, arm="frozen"):
    original = lab85.opponent
    play = lab85.play
    public_cards = {ident(card["species"]): card for card in cards}

    def policy(name, seed, profiles, pivot):
        if name == POKE_ENV:
            return PokeEnvSimpleAdapted(profiles)
        if name == ABRA:
            return AbraCourse(abra, args.parser_source, args.parser_runtime, cards, profiles)
        if name == CHOMP:
            return abra_chomp.ChompCourse(abra, args.parser_source, args.parser_runtime, cards, profiles, chomp)
        if name == nidozo_opponent.NAME:
            if getattr(args, "nidozo_deepseek", False):
                service = Service(FLASH, getenv("DEEPSEEK_API_KEY"), limit=96)
                stack.callback(service.close)
                return nidozo_opponent.NidozoDeepSeekCourse(
                    nidozo, args.parser_source, args.parser_runtime, profiles, service)
            return nidozo_opponent.NidozoCourse(nidozo, args.parser_source, args.parser_runtime, profiles)
        if name in champions_lab_opponent.NAMES:
            return champions_lab_opponent.ChampionsLabCourse(arena, translator, rebuild, cards, profiles, name)
        if name == ALPHAMON:
            alpha = reviewed_alphamon(args.source, args.alpha_device)
            return alphamon_opponent.AlphaMonCourse(alpha, profiles, args.alpha_rollouts, args.alpha_tokens)
        if name == JEV_POKE:
            service = Service(JEV, getenv("TYPESAFE_API_KEY"), args.jev_attempts_per_match)
            stack.callback(service.close)
            return jev_poke_opponent.JevPokeCourse(
                jev_runtime, profiles, service, reply_seconds=getattr(args, "jev_reply_seconds", 4.))
        if name == VGC_BENCH:
            actor = reviewed_actor(args.source / "bc-100.zip")
            return VgcBenchCourse(actor, args.source, args.runtime, profiles, public_cards)
        if name == CHAMPTEAMS:
            return ChampTeamsCourse(arena, translator, rebuild, cards, profiles)
        if name == EZPE:
            return ezpe_opponent.EzpeCourse(arena, translator, rebuild, cards, profiles)
        if name == SHOWDOWN_BRAIN:
            components = showdown_brain_opponent.load_policy(args.source, args.runtime, args.parser_runtime)
            return showdown_brain_opponent.ShowdownBrainCourse(
                components, args.parser_source, args.parser_runtime, profiles)
        if name in ROTOM:
            actor = reviewed_rotom(args.source, args.runtime, args.parser_runtime, ROTOM[name])
            return rotomai_opponent.RotomCourse(actor, args.parser_source, args.parser_runtime, profiles)
        return original(name, seed, profiles, pivot)

    def record(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate):
        result = play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate)
        if isinstance(opponent, (VgcBenchCourse, ChampTeamsCourse, rotomai_opponent.RotomCourse,
                                 ezpe_opponent.EzpeCourse, showdown_brain_opponent.ShowdownBrainCourse,
                                 AbraCourse, jev_poke_opponent.JevPokeCourse, alphamon_opponent.AlphaMonCourse,
                                 nidozo_opponent.NidozoCourse, champions_lab_opponent.ChampionsLabCourse)):
            result["external_policy"] = dict(opponent.metrics)
        if isinstance(opponent, (jev_poke_opponent.JevPokeCourse, nidozo_opponent.NidozoDeepSeekCourse)):
            result["opponent_api"] = list(opponent.service.records)
        if isinstance(opponent, abra_chomp.ChompCourse):
            result["external_preview"] = opponent.preview_record
        return result

    with ExitStack() as stack:
        if args.opponent == ABRA:
            abra = stack.enter_context(AbraEngine(args.source))
        if args.opponent == CHOMP:
            abra = stack.enter_context(AbraEngine(args.battle_source))
            chomp = stack.enter_context(AbraEngine(args.runtime, abra_chomp.BRIDGE))
        if args.opponent == nidozo_opponent.NAME:
            nidozo = nidozo_opponent.adviser(args.runtime, args.parser_runtime)
        if args.opponent == JEV_POKE:
            jev_runtime = stack.enter_context(jev_poke_opponent.JevPokeEngine(args.runtime))
        if args.opponent in (CHAMPTEAMS, EZPE, *champions_lab_opponent.NAMES):
            translator, rebuild = champteams_opponent.load_observer(args.quicksilver, args.ace_trainer)
            bridge = ezpe_opponent.RUNTIME if args.opponent == EZPE else champteams_opponent.RUNTIME
            if args.opponent in champions_lab_opponent.NAMES:
                bridge = champions_lab_opponent.BRIDGE
            arena = stack.enter_context(ArenaEngine(args.runtime, args.quicksilver, bridge=bridge))
        stack.enter_context(patch.object(lab85, "opponent", policy))
        stack.enter_context(patch.object(lab85, "play", record))
        return study.evaluate_arm(root, cards, args.opponent, args, arm, spec)


@cache
def reviewed_actor(path):
    return vgc_bench_checkpoint.load_reviewed_actor(path)


@cache
def reviewed_rotom(source, runtime, parser_runtime, arm):
    from ..battle_league import configure_torch

    configure_torch()
    return rotomai_opponent.load_policy(source, runtime, parser_runtime, arm)


@cache
def reviewed_alphamon(source, device):
    from ..battle_league import configure_torch

    configure_torch()
    return alphamon_opponent.AlphaMonRuntime(source, device)


def source_lock(args):
    if args.opponent == ABRA:
        return abra_fingerprints(args.source, args.parser_source, args.parser_runtime)
    if args.opponent == CHOMP:
        battle = abra_fingerprints(args.battle_source, args.parser_source, args.parser_runtime)
        expected = abra_chomp.PINNED | {name: sha256(stub.encode()).hexdigest() for name, stub in abra_chomp.ADAPTERS.items()}
        actual = {name: sha256((args.runtime / name).read_bytes()).hexdigest() for name in expected}
        if actual != expected:
            raise ValueError("The reviewed CHOMP runtime changed")
        return {"source": abra_chomp.COMMIT, "license": "MIT", "lineage": "ABRA", "runtime": actual, "battle": battle,
                "draft": "course Joint", "preview": "CHOMP v1 model and LP with neutral Showdown Gen 9 damage facts",
                "preview_bridge_sha256": sha256(abra_chomp.BRIDGE.read_bytes()).hexdigest(),
                "preview_adapter_sha256": sha256(Path(abra_chomp.__file__).read_bytes()).hexdigest()}
    if args.opponent == nidozo_opponent.NAME:
        return nidozo_opponent.source_lock(args.source, args.runtime, args.parser_source, args.parser_runtime)
    if args.opponent in champions_lab_opponent.NAMES:
        return champions_lab_opponent.source_lock(args.source, args.runtime, args.quicksilver, args.ace_trainer, args.opponent)
    if args.opponent == ALPHAMON:
        source = alphamon_opponent
        assets = source.artifact_lock(args.source)
        if assets["release-era-source.zip"] != source.ARCHIVE or assets["alphamon_finetuned__best.pt"] != source.WEIGHTS:
            raise ValueError("The AlphaMon fixture differs from the reviewed release")
        return {"source": source.REVISION, "license": "MIT code; AGPL-3.0 model card", "lineage": "AlphaMon",
                "assets": assets, "implementation": sha256(Path(source.__file__).read_bytes()).hexdigest(),
                "draft": "course Joint", "preview": "native exhaustive value", "battle": "native Monte Carlo",
                "vocabulary": "inferred Showdown snapshot before CAP Flox", "alpha_device": args.alpha_device,
                "alpha_rollouts": args.alpha_rollouts, "alpha_tokens": args.alpha_tokens}
    if args.opponent == JEV_POKE:
        return {"source": jev_poke_opponent.COMMIT, "license": "MIT", "lineage": "Jev-Poke",
                "runtime": jev_poke_opponent.runtime_lock(args.source, args.runtime),
                "draft": "course Joint", "preview": "upstream L2", "battle": "upstream L2",
                "provider": JEV, "attempts_per_match": args.jev_attempts_per_match,
                "reply_seconds": getattr(args, "jev_reply_seconds", 4.)}
    if args.opponent == POKE_ENV:
        source = {name: sha256((args.source / name).read_bytes()).hexdigest() for name in SOURCE_FILES}
        if source != SOURCE_FILES:
            raise ValueError("The reviewed upstream source fixture does not match")
        return {"source": SOURCE, "source_sha256": source, "license": "MIT"}
    if args.opponent == CHAMPTEAMS:
        manifest = read(args.runtime / "manifest.json")
        source = sha256((args.source / "champteams-source.zip").read_bytes()).hexdigest()
        if source != champteams_opponent.SOURCE_SHA256 or manifest["archive_sha256"] != source:
            raise ValueError("ChampTeams source differs from the reviewed archive")
        assets = {path.relative_to(args.runtime).as_posix(): sha256(path.read_bytes()).hexdigest()
                  for path in args.runtime.rglob("*") if path.is_file() and path.name != "manifest.json"}
        if assets != manifest["assets"]:
            raise ValueError("Vendored ChampTeams runtime changed")
        files = (Path(champteams_opponent.__file__), champteams_opponent.RUNTIME)
        return {"source": champteams_opponent.SOURCE_COMMIT, "source_sha256": source, "license": "MIT",
                "assets": assets, "preview": "Arena planBring on public sheets", "draft": "course tactical",
                "implementation": {path.name: sha256(path.read_bytes()).hexdigest() for path in files}}
    if args.opponent == EZPE:
        runtime = ezpe_opponent.runtime_lock(args.source, args.runtime)
        simulator = args.quicksilver / "pokemon/sim/engine.js"
        paths = (Path(ezpe_opponent.__file__), ezpe_opponent.RUNTIME, Path(champteams_opponent.__file__), simulator)
        return {"source": ezpe_opponent.COMMIT, "source_sha256": ezpe_opponent.SOURCE_SHA256, "license": "MIT",
                "assets": runtime, "preview": "course Joint", "draft": "course Joint",
                "implementation": {str(path): sha256(path.read_bytes()).hexdigest() for path in paths}}
    if args.opponent in ROTOM:
        source = rotomai_opponent
        arm = ROTOM[args.opponent]
        weights, _, expected = source.WEIGHTS[arm]
        digest = source.hash_bytes((args.source / weights).read_bytes())
        if digest != expected:
            raise ValueError("RotomAI's weights differ from the official release")
        return {"source": source.COMMIT, "license": "MIT", "weights_sha256": digest,
                "source_sha256": source.SOURCE_SHA256, "lineage": "RotomAI",
                "assets": source.runtime_fingerprints(args.source, args.runtime),
                "parser": vgc_bench_observation.parser_fingerprints(args.parser_source, args.parser_runtime),
                "preview": "RotomAI heuristic", "draft": "course tactical",
                "implementation": {Path(module.__file__).name: sha256(Path(module.__file__).read_bytes()).hexdigest()
                                   for module in (source, vgc_bench_observation)}}
    if args.opponent == SHOWDOWN_BRAIN:
        source = showdown_brain_opponent
        assets = source.runtime_lock(args.source, args.runtime)
        return {"source": source.COMMIT, "source_sha256": source.SOURCE_SHA256, "license": "MIT",
                "lightgbm_wheel_sha256": source.WHEEL_SHA256, "assets": assets,
                "doubles_value_sha256": assets[source.MODEL], "lineage": "Showdown Brain",
                "parser": vgc_bench_observation.parser_fingerprints(args.parser_source, args.parser_runtime),
                "draft": "course Joint", "preview": "course Joint", "native_doubles_prior": "uniform fallback",
                "implementation": {Path(module.__file__).name: sha256(Path(module.__file__).read_bytes()).hexdigest()
                                   for module in (source, vgc_bench_observation)}}
    reviewed = vgc_bench_observation.parser_fingerprints(args.source, args.runtime)
    weights = sha256((args.source / "bc-100.zip").read_bytes()).hexdigest()
    if weights != vgc_bench_checkpoint.BC_SHA256:
        raise ValueError("The actor's published weights do not match")
    modules = (vgc_bench_checkpoint, vgc_bench_observation, vgc_bench_opponent)
    return {"source": "d79f9532947ac114dce1dda2456a590afcd375b2", "license": "MIT",
            "weights_sha256": weights, "runtime": reviewed, "preview": "actor", "draft": "course tactical",
            "implementation": {Path(module.__file__).name: sha256(Path(module.__file__).read_bytes()).hexdigest()
                               for module in modules}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ace-trainer", type=Path, required=True)
    parser.add_argument("--quicksilver", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path("checkpoints/research-learn80/preview-outcome-v1"))
    parser.add_argument("--opponent", choices=(POKE_ENV, VGC_BENCH, CHAMPTEAMS, EZPE, SHOWDOWN_BRAIN, ABRA, CHOMP, JEV_POKE, ALPHAMON,
                                               nidozo_opponent.NAME, *champions_lab_opponent.NAMES, *ROTOM),
                        default=POKE_ENV)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--battle-source", type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--parser-source", type=Path)
    parser.add_argument("--parser-runtime", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--jev-attempts-per-match", type=int, default=0)
    parser.add_argument("--alpha-device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--alpha-rollouts", type=int, default=32)
    parser.add_argument("--alpha-tokens", type=int, default=48)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.pairs < 2 or args.workers < 1:
        parser.error("Use a fresh output and at least two paired pools")
    if args.opponent in (VGC_BENCH, CHAMPTEAMS, EZPE, SHOWDOWN_BRAIN, JEV_POKE, nidozo_opponent.NAME,
                         *champions_lab_opponent.NAMES, *ROTOM) and args.runtime is None:
        parser.error("This adapter needs the reviewed --runtime")
    max_api = args.pairs * 2 * args.jev_attempts_per_match
    if args.opponent == JEV_POKE:
        if not 1 <= args.jev_attempts_per_match <= 12 or max_api > 48 or not getenv("TYPESAFE_API_KEY"):
            parser.error("Jev-Poke needs a TypeSafe key, at most 12 attempts per game and 48 in total")
    elif args.jev_attempts_per_match:
        parser.error("--jev-attempts-per-match is supported for Jev-Poke only")
    if args.opponent in (*ROTOM, SHOWDOWN_BRAIN, ABRA, CHOMP, nidozo_opponent.NAME) and (args.parser_source is None or args.parser_runtime is None):
        parser.error("This adapter needs the audited --parser-source and --parser-runtime")
    if args.opponent == CHOMP and (args.battle_source is None or args.runtime is not None):
        parser.error("CHOMP needs its published DODUO --battle-source and builds its own isolated runtime")
    if args.opponent == ALPHAMON and not (8 <= args.alpha_rollouts <= 128 and 16 <= args.alpha_tokens <= 128):
        parser.error("Use bounded AlphaMon rollouts and token counts")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != args.pairs or any(
            not blind85.used_pools(cards, root).isdisjoint(pools.values())
            for root in (Path("."), *args.prior_workspace)):
        raise ValueError("The external match experiment requires fresh pools")
    spec = read(Path("checkpoints/research80/draft-bundles-candidate.json"))
    if args.opponent == CHOMP:
        args.runtime = (args.output / "reviewed-chomp").resolve()
        abra_chomp.reviewed_files(args.source, args.runtime)
    if args.opponent == nidozo_opponent.NAME and not args.runtime.exists():
        nidozo_opponent.install(args.source, args.runtime)
    source = source_lock(args)
    args.arms, args.opponents, args.lineup, args.deepseek = ["frozen"], [args.opponent], args.teacher, None
    lock = study.snapshot(args, cards, spec)
    adapter = Path(__file__)
    adapter_hash = sha256(adapter.read_bytes()).hexdigest()
    save(args.output / "registration.json", {"pools": pools, "lock": lock, "adapter_sha256": adapter_hash,
         **source, "stage": "development", "max_api_attempts": max_api})
    started = perf_counter()
    records = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        jobs = {workers.submit(measure, root, cards, args, spec): root for root in roots}
        for job in as_completed(jobs):
            root = jobs[job]
            games, cpu = job.result()
            if {game["actor"] for game in games} != {"p1", "p2"} or len(games) != 2:
                raise ValueError("Missing opposite seats")
            records[root] = games
            save(args.output / "batches" / f"{root}.json", {"games": games, "python_cpu": cpu})
            print(args.opponent, root, sum(game["winner"] == game["actor"] for game in games), "/ 2", flush=True)
    if (lock != study.snapshot(args, cards, spec) or adapter_hash != sha256(adapter.read_bytes()).hexdigest()
            or source != source_lock(args)):
        raise RuntimeError("Inputs changed during external matches")
    report = {args.opponent: summarize(list(records.values()))}
    if args.opponent == JEV_POKE:
        calls = [call for games in records.values() for game in games for call in game["opponent_api"]]
        report[args.opponent]["opponent_api"] = {
            "attempts": len(calls), "responses": sum(call["outcome"] == "response" for call in calls),
            "measured_usage_usd": sum(call.get("peak_usd", 0.) for call in calls),
            "total_wait_seconds": sum(call["seconds"] for call in calls),
        }
    quicksilver80.print_report(report)
    save(args.output / "matches.json", {"pools": pools, "report": report, "records": records,
                                      "stage": "development", "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
