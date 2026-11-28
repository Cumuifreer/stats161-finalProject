"""Collect paired local and external teacher labels on the same Showdown trajectories."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..battle_value import opponent
from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, DRAFT, ident
from ..sim import SEATS, Showdown, fingerprint, play_game
from ..tactics import load_card_profiles
from . import champions_lab_opponent, pikapro_imitation
from .champteams_opponent import ArenaEngine, load_observer
from .pikapro_matches import action_vocabulary
from .pikapro_selfplay import shared_actions
from .terminal_gate_audit import digest


TEACHERS = ("forecast-replies", "champions-lab-search")


class PairedTeacher:
    needs_proxy_evidence = True
    needs_own_proposals = True
    needs_preview_request = True

    def __init__(self, actor, forecast, lab, demonstrations):
        self.actor, self.forecast, self.lab = actor, forecast, lab
        self.demonstrations = demonstrations
        self.metrics = Counter()

    def choose_with_public_history(self, decision, seat, evidence):
        action = decision.validate(self.actor(decision))
        if decision.phase == DRAFT:
            return action
        self.forecast.observe(decision)
        labels = (action, action)
        if decision.phase == BATTLE:
            labels = (self.forecast.rank(decision)[0][0],
                      self.lab.choose_with_public_history(decision, seat, evidence))
            self.metrics["battle_labels_disagree"] += labels[0] != labels[1]
        self.forecast.record(decision, action)
        retained = []
        for demo, label in zip(self.demonstrations, labels, strict=True):
            size = len(demo.rows)
            demo.record(decision, seat, evidence, decision.validate(label))
            retained.append(len(demo.rows) > size)
        if not all(retained):
            for demo, ok in zip(self.demonstrations, retained, strict=True):
                if ok:
                    demo.rows.pop()
            self.metrics["dropped_pairs"] += 1
        return action


def collect_shard(args, cards, jobs, index):
    torch.set_num_threads(1)
    engine, rl = pikapro_imitation.native_runtime(args)
    space = engine.ActionSpace("gen9vgc")
    allowed, vocabulary = shared_actions(space), action_vocabulary(cards)
    public = {ident(card["species"]): card for card in cards}
    profiles = load_card_profiles(cards, with_sets=True)
    translator, rebuild = load_observer(args.quicksilver, args.ace_trainer)
    data = [[], []]
    counts = Counter()
    coverage = [Counter(), Counter()]
    with (Showdown() as showdown,
          ArenaEngine(args.lab_runtime, args.quicksilver, bridge=champions_lab_opponent.BRIDGE) as lab):
        for root, held in jobs:
            for seat in SEATS:
                demos = [pikapro_imitation.Demonstration(engine, rl, public, space, allowed, vocabulary, "archived-rival")
                         for _ in TEACHERS]
                researcher = champions_lab_opponent.ChampionsLabCourse(
                    lab, translator, rebuild, cards, profiles, champions_lab_opponent.SEARCH)
                mixed = PairedTeacher(opponent(profiles, "joint" if root % 2 else "forecast"),
                                      opponent(profiles, "forecast-replies"), researcher, demos)
                policies = {other: mixed if other == seat else opponent(profiles, "forecast-replies") for other in SEATS}
                clocks = defaultdict(list)
                winner = play_game(showdown, cards, policies, root, clocks)
                if any(event for series in clocks.values() for _, _, event in series):
                    raise RuntimeError(f"Clock or legality event in teacher collection at {root}")
                result = 0 if winner is None else 1 if winner == seat else -1
                counts["games"] += 1
                counts.update(mixed.metrics)
                counts.update({f"external_{key}": value for key, value in researcher.metrics.items()})
                for rows, audit, demo in zip(data, coverage, demos, strict=True):
                    audit.update(demo.audit)
                    rows.extend((*row, result, int(held)) for row in demo.rows)
    names = ("obs", "features", "mask", "label", "style", "result", "held")
    for teacher, rows in zip(TEACHERS, data, strict=True):
        path = args.output / teacher / f"shard-{index:04}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **{name: np.asarray(column) for name, column in zip(names, zip(*rows), strict=True)})
    counts["recorded_pairs"] = len(data[0])
    counts["held_pairs"] = sum(row[-1] for row in data[0])
    return counts, coverage, allowed.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "runtime", "lab-source", "lab-runtime", "quicksilver", "ace-trainer", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag, default in (("train-pools", 512), ("held-pools", 96), ("workers", 8)):
        parser.add_argument(f"--{flag}", type=int, default=default)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or min(args.train_pools, args.held_pools, args.workers) < 1:
        parser.error("Use a fresh output and positive pool and worker counts")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.train_pools + args.held_pools))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(roots) or any(not used_pools(cards, root).isdisjoint(pools.values())
                                                   for root in (Path("."), *args.prior_workspace)):
        raise ValueError("Teacher collection requires fresh development pools")

    def snapshot():
        files = (Path(__file__), Path("pokemon_agent/battle_value.py"), args.source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl")
        external = champions_lab_opponent.source_lock(args.lab_source, args.lab_runtime, args.quicksilver, args.ace_trainer,
                                                     champions_lab_opponent.SEARCH)
        return {"training_inputs": pikapro_imitation.source_lock() | {str(file): digest(file) for file in files},
                "external": external}

    lock = snapshot()
    plan = {"pools": pools, "stage": "paired development demonstrations", "inputs": lock,
            "catalog": fingerprint(cards), "train_pools": args.train_pools, "held_pools": args.held_pools,
            "roll_in": "Joint or Forecast vs Forecast-replies, swap seats by pool",
            "labels": "Both teachers label the same Battle position. Preview label is actual roll-in choice.",
            "api_cost_usd": 0.}
    save(args.output / "registration.json", plan | {"teachers": TEACHERS})
    for teacher in TEACHERS:
        save(args.output / teacher / "registration.json", plan | {"teacher": teacher})
    jobs = [(root, i >= args.train_pools) for i, root in enumerate(roots)]
    counts, coverage, action_indices = Counter(), [Counter(), Counter()], None
    start = perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(collect_shard, args, cards, jobs[offset:offset+24], index)
                   for index, offset in enumerate(range(0, len(jobs), 24))]
        for count, future in enumerate(as_completed(futures), 1):
            statistics, audits, indices = future.result()
            if action_indices is not None and indices != action_indices:
                raise RuntimeError("Worker legal action spaces diverged")
            action_indices = indices
            counts.update(statistics)
            for aggregate, audit in zip(coverage, audits, strict=True):
                aggregate.update(audit)
            print(f"Completed {count}/{len(futures)} shards and {counts['recorded_pairs']} paired labels", flush=True)
    if lock != snapshot() or counts["games"] != 2*len(roots):
        raise RuntimeError("The registered inputs or completed game count changed")
    if counts["dropped_pairs"] > .03 * (counts["recorded_pairs"] + counts["dropped_pairs"]):
        raise RuntimeError("Too many positions failed the legal action projection")
    result = {"pools": pools, "counts": dict(counts), "action_indices": action_indices,
              "wall_seconds": perf_counter() - start}
    for teacher, audit in zip(TEACHERS, coverage, strict=True):
        folder = args.output / teacher
        hashes = {file.name: digest(file) for file in sorted(folder.glob("shard-*.npz"))}
        save(folder / "completed.json", result | {"teacher_audit": dict(audit), "sha256": hashes})
    save(args.output / "completed.json", result)
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
