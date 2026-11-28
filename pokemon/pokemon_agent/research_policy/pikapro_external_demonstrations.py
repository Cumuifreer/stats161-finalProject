"""Record actual moves and terminal returns from a diverse Showdown roll-in."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..game import BATTLE, DRAFT, ident
from ..joint import JointPolicy
from ..sim import SEATS, Showdown, fingerprint, play_game
from ..tactics import load_card_profiles
from . import battle_horizons, champions_lab_opponent, external_matches, ezpe_opponent, pikapro_imitation, pikapro_matches
from .champteams_opponent import ArenaEngine, load_observer
from .pikapro_selfplay import shared_actions
from .terminal_gate_audit import digest


FAMILIES = (champions_lab_opponent.SEARCH, external_matches.EZPE)
COLUMNS = ("obs", "features", "mask", "label", "style", "result", "held", "root", "family")
HORIZON_COLUMNS = ("seat", "turn", "future", "future_observed")


class ActualDemonstration(pikapro_imitation.Demonstration):
    needs_preview_request = True

    def choose_with_public_history(self, decision, seat, evidence):
        native = getattr(self.policy, "choose_with_public_history", None)
        if native and (decision.phase == BATTLE or getattr(self.policy, "needs_preview_request", False)):
            action = native(decision, seat, evidence)
        else:
            action = self.policy(decision)
        action = decision.validate(action)
        if decision.phase != DRAFT:
            self.record(decision, seat, evidence, action)
        return action

    def for_game(self, seat):
        return self.rows


class HorizonDemonstration(ActualDemonstration):
    def __init__(self, *args):
        super().__init__(*args)
        self.timeline, self.recorded_turns = {}, []

    def record(self, decision, seat, evidence, action):
        mark = battle_horizons.position(decision, seat, evidence)
        if mark is not None:
            turn, raw = mark
            if turn in self.timeline:
                raise RuntimeError("A regular turn was observed twice by the same seat")
            self.timeline[turn] = raw
        count = len(self.rows)
        super().record(decision, seat, evidence, action)
        if len(self.rows) > count:
            self.recorded_turns.append(mark[0] if mark is not None else 0)

    def for_game(self, seat):
        for row, turn in zip(self.rows, self.recorded_turns, strict=True):
            if turn:
                future, observed = battle_horizons.targets(turn, self.timeline[turn], self.timeline)
                yield row, (SEATS.index(seat), turn, future, observed)


def collect(jobs, cards, args):
    torch.set_num_threads(1)
    pikapro, rl = pikapro_imitation.native_runtime(args)
    args.device = "cpu"
    _, [(model, allowed, mode, typing)] = pikapro_matches.load(args, [args.checkpoint], cards)
    space = pikapro.ActionSpace("gen9vgc")
    if not np.array_equal(allowed, shared_actions(space)):
        raise ValueError("The roll-in action space differs from the recorded policy")
    vocabulary = pikapro_matches.action_vocabulary(cards)
    public = {ident(card["species"]): card for card in cards}
    profiles = load_card_profiles(cards, with_sets=True)
    translator, rebuild = load_observer(args.quicksilver, args.ace_trainer)
    local, metrics = [], Counter()
    demo_class = HorizonDemonstration if args.horizons else ActualDemonstration
    with ExitStack() as stack:
        engine = stack.enter_context(Showdown())
        lab = stack.enter_context(ArenaEngine(args.lab_runtime, args.quicksilver, bridge=champions_lab_opponent.BRIDGE))
        ezpe = stack.enter_context(ArenaEngine(args.ezpe_runtime, args.quicksilver, bridge=ezpe_opponent.RUNTIME))
        for root, family, student, held in jobs:
            for seat, opposing_seat in (SEATS, SEATS[::-1]):
                learner = (pikapro_matches.LearnedCourse(rl, model, allowed, public, profiles, "cpu", mode, typing)
                           if student else JointPolicy(profiles))
                if family == 0:
                    teacher = champions_lab_opponent.ChampionsLabCourse(lab, translator, rebuild, cards, profiles, FAMILIES[family])
                else:
                    teacher = ezpe_opponent.EzpeCourse(ezpe, translator, rebuild, cards, profiles)
                recorded = demo_class(pikapro, rl, public, space, allowed, vocabulary, "archived-rival", teacher)
                clocks = defaultdict(list)
                winner = play_game(engine, cards, {seat: recorded, opposing_seat: learner}, root, clocks)
                if any(event for series in clocks.values() for _, _, event in series):
                    raise RuntimeError(f"Clock or legality event in external collection at pool {root}")
                result = 0 if winner is None else 1 if winner == seat else -1
                if args.horizons:
                    for row, extra in recorded.for_game(seat):
                        local.append((*row, result, int(held), root, family, *extra))
                        metrics["regular_turns"] += 1
                        for horizon, observed in zip(battle_horizons.HORIZONS, extra[-1], strict=True):
                            metrics[f"observed_horizon_{horizon}"] += int(observed)
                else:
                    local.extend((*row, result, int(held), root, family) for row in recorded.for_game(seat))
                name = FAMILIES[family]
                rollin = "student" if student else "joint"
                metrics["games"] += 1
                metrics[f"{name}/{rollin}/games"] += 1
                metrics[f"{name}/{rollin}/wins"] += result == 1
                metrics.update(recorded.audit)
                metrics.update({f"{name}/{key}": value for key, value in teacher.metrics.items()})
    path = args.output / f"shard-{jobs[0][0]}.npz"
    with path.open("xb") as stream:
        columns = COLUMNS + HORIZON_COLUMNS if args.horizons else COLUMNS
        np.savez_compressed(stream, **{name: np.asarray(column) for name, column in zip(columns, zip(*local), strict=True)})
    return path.name, digest(path), metrics, allowed.tolist()


def snapshot(args):
    paths = [Path(__file__), Path(pikapro_matches.__file__).with_name("pikapro_entities.py"),
             Path(external_matches.__file__), args.checkpoint, args.checkpoint.parent / "config.json",
             args.source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl"]
    if args.horizons:
        paths.extend((Path(battle_horizons.__file__), Path("pokemon_agent/sim.py"), Path("pokemon_agent/game.py")))
    lab = champions_lab_opponent.source_lock(args.lab_source, args.lab_runtime, args.quicksilver, args.ace_trainer, FAMILIES[0])
    ezpe = SimpleNamespace(opponent=FAMILIES[1], source=args.ezpe_source, runtime=args.ezpe_runtime,
                           quicksilver=args.quicksilver, ace_trainer=args.ace_trainer)
    return {"shared": pikapro_imitation.source_lock() | {str(p): digest(p) for p in paths},
            "external": {FAMILIES[0]: lab, FAMILIES[1]: external_matches.source_lock(ezpe)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "ace-trainer", "quicksilver", "checkpoint", "lab-source", "lab-runtime",
                 "ezpe-source", "ezpe-runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("train-pools", 3072), ("held-pools", 384), ("workers", 6)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--horizons", action="store_true", help="Keep regular Battle turns with observed future labels")
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or min(args.train_pools, args.held_pools, args.workers) < 1:
        parser.error("Use a fresh output and positive pool and worker counts")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.train_pools + args.held_pools))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(roots) or any(not used_pools(cards, workspace).isdisjoint(pools.values())
                                                   for workspace in (Path("."), *args.prior_workspace)):
        raise ValueError("External interaction data requires fresh development pools")
    inputs = snapshot(args)
    save(args.output / "registration.json", {"pools": pools, "catalog": fingerprint(cards), "inputs": inputs,
         "stage": "executed external moves from actual full development games", "train_pools": args.train_pools,
         "held_pools": args.held_pools, "families": FAMILIES, "rollin": "alternate Joint and locked entity PPO by pool",
         "api_cost_usd": 0, "horizons": battle_horizons.HORIZONS if args.horizons else [],
         "tactical_targets": battle_horizons.TARGETS if args.horizons else []})
    jobs = [(root, i % len(FAMILIES), (i // len(FAMILIES)) % 2 == 1, i >= args.train_pools)
            for i, root in enumerate(roots)]
    started, counts, hashes, legal = perf_counter(), Counter(), {}, None
    for name, checksum, metrics, allowed in parallel(collect, jobs, args.workers, cards, args):
        if legal is not None and legal != allowed:
            raise RuntimeError("Collecting workers disagree on the action space")
        legal = allowed
        hashes[name] = checksum
        counts.update(metrics)
        print(f"Completed {counts['games']}/{2*len(roots)} games and {counts['recorded']} native labels", flush=True)
    if counts["games"] != 2 * len(roots) or snapshot(args) != inputs:
        raise RuntimeError("External collection missed games or the locked inputs changed")
    save(args.output / "completed.json", {"pools": pools, "action_indices": legal, "sha256": hashes,
         "counts": dict(counts), "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
