"""Evaluate learned policies in full Showdown games against reviewed external styles."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ..blind85 import used_pools
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..game import BATTLE, DRAFT, PREVIEW, ident
from ..sim import SEATS, Showdown, play_game
from ..tactics import load_card_profiles
from . import champions_lab_opponent, ezpe_opponent, external_matches, pikapro_matches, pikapro_selfplay
from .abra_opponent import ABRA, AbraCourse, AbraEngine
from .champteams_opponent import ArenaEngine, load_observer
from .external_controls import summarize
from .pikapro_entities import ENTITY_MODELS
from .pikapro_parity import WHEEL
from .pikapro_phase_ablation import SplitPolicy
from .pikapro_role_lineup import HEAD, load_role
from .terminal_gate_audit import digest


def evaluate(roots, cards, args):
    torch.set_num_threads(1)
    fixed = args.battle_checkpoint or args.preview_checkpoint
    checkpoints = [*args.checkpoint, fixed] if fixed else args.checkpoint
    role_paths = {path for path in checkpoints if read(path.parent / "config.json").get("lineup_head") == HEAD}
    rl, ordinary = pikapro_matches.load(args, [path for path in checkpoints if path not in role_paths], cards)
    remaining = iter(ordinary)
    actors = [None if path in role_paths else next(remaining) for path in checkpoints]
    fixed_model = None
    if fixed:
        fixed_model, fixed_mask, fixed_mode, fixed_typing = actors.pop()
        if any(not np.array_equal(allowed, fixed_mask) or (mode, typing) != (fixed_mode, fixed_typing)
               for _, allowed, mode, typing in (row for row in actors if row is not None)):
            raise ValueError("Preview and the fixed Battle executor require the same observation and legal action space")
    if args.lineup_rerank:
        from pikapro import ActionSpace

        from .pikapro_paired_lineups import LineupReranker

        anchor = actors[0][0]
        space = ActionSpace("gen9vgc")
        if fixed_typing != "legacy" or fixed_mode != "legacy" or anchor.action_context is not None:
            raise ValueError("The paired lineup reranker expects the native public observation")
        for i, row in enumerate(actors[1:], 1):
            if row is None:
                model = load_role(checkpoints[i], space, fixed_mask, args.device)
                allowed, mode, typing = fixed_mask, fixed_mode, fixed_typing
            else:
                model, allowed, mode, typing = row
            if model.action_context is not None:
                raise ValueError("A lineup reranker requires a compatible observation")
            actors[i] = (LineupReranker(anchor, model, space, allowed), allowed, mode, typing)
    public = {ident(card["species"]): card for card in cards}
    profiles = load_card_profiles(cards, with_sets=True)
    games = {name: {} for name in args.arm_names}
    with ExitStack() as stack:
        engine = stack.enter_context(Showdown())
        lab = args.opponent == champions_lab_opponent.SEARCH
        if args.opponent == ABRA:
            abra = stack.enter_context(AbraEngine(args.external_source))

            def make_rival():
                return AbraCourse(abra, args.parser_source, args.parser_runtime, cards, profiles)
        else:
            translator, rebuild = load_observer(args.quicksilver, args.ace_trainer)
            bridge = champions_lab_opponent.BRIDGE if lab else ezpe_opponent.RUNTIME
            arena = stack.enter_context(ArenaEngine(args.external_runtime, args.quicksilver, bridge=bridge))

            def make_rival():
                if lab:
                    return champions_lab_opponent.ChampionsLabCourse(arena, translator, rebuild, cards, profiles, args.opponent)
                return ezpe_opponent.EzpeCourse(arena, translator, rebuild, cards, profiles)
        for root in roots:
            for name, (model, allowed, mode, typing) in zip(args.arm_names, actors, strict=True):
                paired = games[name].setdefault(root, [])
                for seat, other in (SEATS, SEATS[::-1]):
                    if fixed_model is None:
                        actor = pikapro_matches.LearnedCourse(rl, model, allowed, public, profiles,
                                                             args.device, mode, typing)
                    else:
                        preview, battle = (fixed_model, model) if args.preview_checkpoint else (model, fixed_model)
                        actor = SplitPolicy(rl, preview, battle, allowed, public, profiles, mode, typing)
                    rival = make_rival()
                    clocks = defaultdict(list)
                    winner = play_game(engine, cards, {seat: actor, other: rival}, root, clocks)
                    for rows in clocks.values():
                        phases = [phase for phase, _, _ in rows]
                        if (phases.count(DRAFT) != 6 or phases.count(PREVIEW) != 1 or BATTLE not in phases
                                or any(event for _, _, event in rows)):
                            raise RuntimeError(f"Incomplete stage, clock or legality event at pool {root}")
                    paired.append({"actor": seat, "winner": winner, "predictor": dict(actor.metrics),
                                   "opponent_policy": dict(rival.metrics),
                                   "battle_ms": [ms for phase, ms, _ in clocks[seat] if phase == BATTLE]})
                    if fixed_model is not None:
                        if actor.lineup is None:
                            raise RuntimeError("The split policy did not execute Preview")
                        paired[-1].update(lineup=actor.lineup,
                                          preview_ms=next(ms for phase, ms, _ in clocks[seat] if phase == PREVIEW))
            if args.preview_checkpoint:
                by_arm = [[game["lineup"] for game in arm[root]] for arm in games.values()]
                if any(lineups != by_arm[0] for lineups in by_arm):
                    raise RuntimeError(f"The fixed Preview chose different lineups at pool {root}")
    return games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ace-trainer", "quicksilver", "source", "runtime", "external-source", "external-runtime", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--opponent", required=True, choices=(champions_lab_opponent.SEARCH, external_matches.EZPE, ABRA))
    parser.add_argument("--parser-source", type=Path)
    parser.add_argument("--parser-runtime", type=Path)
    parser.add_argument("--checkpoint", required=True, action="append", type=Path)
    fixed_stage = parser.add_mutually_exclusive_group()
    fixed_stage.add_argument("--battle-checkpoint", type=Path, help="Use all candidate weights only at Preview")
    fixed_stage.add_argument("--preview-checkpoint", type=Path, help="Use all candidate weights only at Battle")
    parser.add_argument("--lineup-rerank", action="store_true", help="Rerank the first checkpoint's menu with later checkpoints")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--pairs", required=True, type=int)
    parser.add_argument("--workers", default=6, type=int)
    parser.add_argument("--prior-workspace", action="append", default=[], type=Path)
    args = parser.parse_args()
    occurrences = Counter(path.parent.name for path in args.checkpoint)
    names = [path.parent.name if occurrences[path.parent.name] == 1 else f"{path.parent.name}@{path.stem}"
             for path in args.checkpoint]
    if args.output.exists() or args.pairs < 2 or args.workers < 1 or len(names) != len(set(names)):
        parser.error("Use a fresh output directory, unique checkpoint names, and two or more pools")
    if args.opponent == ABRA and (args.parser_source is None or args.parser_runtime is None):
        parser.error("ABRA requires the reviewed parser source and runtime")
    role_rankers = {path for path in args.checkpoint if read(path.parent / "config.json").get("lineup_head") == HEAD}
    if role_rankers and (not args.lineup_rerank or args.checkpoint[0] in role_rankers):
        parser.error("A role checkpoint requires a dense anchor and the paired Preview reranker")
    fixed = args.battle_checkpoint or args.preview_checkpoint
    if fixed and read(fixed.parent / "config.json").get("lineup_head") == HEAD:
        parser.error("A shared execution checkpoint must implement the dense policy interface")
    if args.lineup_rerank:
        if args.battle_checkpoint is None or len(args.checkpoint) < 2:
            parser.error("Reranking requires an anchor, at least one ranker and a fixed Battle checkpoint")
        anchor_hash = digest(args.checkpoint[0])
        if any(read(path.parent / "config.json").get("paired_lineup_anchor_sha256") != anchor_hash
               for path in args.checkpoint[1:]):
            parser.error("Use rankers trained from the first checkpoint")
    args.device = "cpu"
    args.arm_names = names
    external = SimpleNamespace(**(vars(args) | {"source": args.external_source, "runtime": args.external_runtime}))
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(roots) or any(not used_pools(cards, root).isdisjoint(pools.values())
                                                   for root in (Path("."), *args.prior_workspace)):
        raise ValueError("External transfer requires fresh development pools")

    def snapshot():
        files = (Path(__file__), Path(pikapro_matches.__file__), Path(pikapro_selfplay.__file__),
                 Path(external_matches.__file__), Path("pokemon_agent/showdown.cjs"), Path("package-lock.json"),
                 *args.checkpoint, *(path.parent / "config.json" for path in args.checkpoint))
        if any(read(path.parent / "config.json").get("architecture") in ENTITY_MODELS for path in args.checkpoint):
            files += (Path(__file__).with_name("pikapro_entities.py"),)
        if fixed:
            files += (Path(__file__).with_name("pikapro_phase_ablation.py"), fixed, fixed.parent / "config.json")
        if args.lineup_rerank:
            files += (Path(__file__).with_name("pikapro_paired_lineups.py"),)
        if role_rankers:
            files += (Path(__file__).with_name("pikapro_role_lineup.py"),)
        return {"policy": {str(path): digest(path) for path in files}, "wheel_sha256": WHEEL,
                "external": external_matches.source_lock(external)}

    locked = snapshot()
    save(args.output / "registration.json", {"pools": pools, "opponent": args.opponent, "inputs": locked,
         "arms": dict(zip(names, map(str, args.checkpoint), strict=True)),
         "lineup_rerank": args.lineup_rerank,
         "fixed_battle": str(args.battle_checkpoint) if args.battle_checkpoint else None,
         "fixed_preview": str(args.preview_checkpoint) if args.preview_checkpoint else None, "api_attempts": 0})
    records = {name: {} for name in names}
    start = perf_counter()
    for batch in parallel(evaluate, roots, args.workers, cards, args):
        for name, arm in batch.items():
            records[name].update(arm)
        print(f"Completed {len(records[names[0]])}/{len(roots)} paired pools", flush=True)
    if locked != snapshot() or any(arm.keys() != set(roots) for arm in records.values()):
        raise RuntimeError("Inputs changed or paired outcomes are missing")
    reports = {name: summarize([arm[root] for root in roots]) for name, arm in records.items()}
    rates = {name: [mean(g["winner"] == g["actor"] for g in arm[root]) for root in roots]
             for name, arm in records.items()}
    differences = {}
    for j, right in enumerate(names):
        for left in names[:j]:
            diff = [r - l for l, r in zip(rates[left], rates[right], strict=True)]
            differences[f"{right} vs {left}"] = {"difference": mean(diff), "paired_ci95": mean_ci(diff)}
    save(args.output / "matches.json", {"pools": pools, "report": reports, "records": records,
         "differences": differences, "wall_seconds": perf_counter() - start})
    print(reports, differences, flush=True)


if __name__ == "__main__":
    main()
