"""Label real frozen-search finalists with independent public-world Showdown continuations."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random
import subprocess
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from .. import lab85, quicksilver80
from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..game import ident
from ..research_learn80 import draft_matches
from ..sim import Showdown, fingerprint
from . import battle_finalists, champions_lab_opponent
from .abra_opponent import ABRA, AbraCourse, AbraEngine, fingerprints
from .champteams_opponent import ArenaEngine, load_observer
from .pikapro_portable import native
from .pikapro_selfplay import shared_actions
from .terminal_gate_audit import digest


SPEC = Path("checkpoints/research80/draft-bundles-candidate.json")
DRAFT = Path("checkpoints/research-learn80/preview-outcome-v1")
BRIDGE = Path(__file__).with_name("battle_finalist_worker.cjs")
OPPONENTS = ("ace-code", lab85.QUICKSILVER, ABRA, champions_lab_opponent.SEARCH)


class LabelWorker(Showdown):
    def __enter__(self):
        self.process = subprocess.Popen(["node", str(BRIDGE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        return self


def stage(turn):
    return 0 if turn <= 2 else 1 if turn <= 5 else 2


class Frames:
    def __init__(self):
        self.rows = {}

    def accepts(self, turn):
        return stage(turn) not in self.rows

    def add(self, decision, seat, actions, scores, obs, indices, labels):
        turn = decision.observation["turn"]
        self.rows[stage(turn)] = (turn, seat, actions, scores, obs, indices, labels)


class ProbeFrames(Frames):
    def accepts(self, turn):
        return turn not in self.rows and sum(stage(t) == stage(turn) for t in self.rows) < 2

    def add(self, decision, seat, actions, scores, obs, indices, labels):
        from .battle_finalist_probe import alternative

        if alternative(scores):
            turn = decision.observation["turn"]
            self.rows[turn] = (turn, seat, actions, scores, obs, indices, labels)


class EffectFrames(ProbeFrames):
    def add(self, decision, seat, actions, scores, obs, indices, labels):
        turn = decision.observation["turn"]
        self.rows[turn] = (turn, seat, actions, scores, obs, indices, labels)


class PrecisionFrames(EffectFrames):
    def accepts(self, turn):
        return turn in (1, 2) and turn not in self.rows


def outcomes(worker, frame, counts):
    turn, seat, options, scores, obs, indices, worlds = frame
    results = []
    for setup, replies, weights in worlds:
        # Select three high-mass responses from each already confirmed public world.
        top = sorted(range(len(weights)), key=weights.__getitem__, reverse=True)[:3]
        rng = Random(fingerprint(["public-finalist-terminal-v1", seat, setup["events"], setup["lineups"]]))
        draws = [[rng.randrange(65536) for _ in range(4)] for _ in range(2)]
        seeds = draws * 2
        result = worker.call("label", setup=setup, options=options, replies=[replies[j] for j in top], seeds=seeds)
        if "reason" in result:
            counts["label_reconstruction_" + result["reason"]] += 1
            continue
        values = np.asarray(result["matrix"], dtype=np.float32)
        if (values.shape != (len(options), len(top), len(seeds))
                or not np.isin(values, (0., .5, 1.)).all()):
            counts["label_incomplete_world"] += 1
            continue
        counts["terminal_continuations"] += values.size
        weights = np.asarray([weights[j] for j in top])
        results.append(np.sum(values * (weights / weights.sum())[None, :, None], axis=1))
    if len(results) != len(worlds):
        return None
    # Twin continuation controllers are each averaged over fresh shared RNG and
    # plausible simultaneous replies. Keep the controllers separate in the file.
    scores = np.asarray(scores)
    terminals = np.stack(results).mean(0).reshape(len(options), 2, 2).mean(2)
    counts["labeled_frames"] += 1
    counts["labeled_options"] += len(options)
    return {"turn": turn, "seat": seat, "obs": obs.tolist(), "indices": indices,
            "mean_search": scores.mean(0).tolist(), "worst_search": scores.min(0).tolist(),
            "targets": terminals.tolist()}


def opponent_patch(stack, args, cards):
    if args.opponent == ABRA:
        engine = stack.enter_context(AbraEngine(args.abra_source))
        default = lab85.opponent

        def choose(name, seed, profiles, pivot):
            if name == ABRA:
                return AbraCourse(engine, args.parser_source, args.parser_runtime, cards, profiles)
            return default(name, seed, profiles, pivot)

        stack.enter_context(patch.object(lab85, "opponent", choose))
    if args.opponent == champions_lab_opponent.SEARCH:
        engine = stack.enter_context(ArenaEngine(args.lab_runtime, args.quicksilver, bridge=champions_lab_opponent.BRIDGE))
        translator, rebuild = load_observer(args.quicksilver, args.ace_trainer)
        default = lab85.opponent

        def choose(name, seed, profiles, pivot):
            if name == args.opponent:
                return champions_lab_opponent.ChampionsLabCourse(engine, translator, rebuild, cards, profiles, name)
            return default(name, seed, profiles, pivot)

        stack.enter_context(patch.object(lab85, "opponent", choose))


def settings(args, spec):
    return (args.ace_trainer, spec["variant"], spec["preview"], None, None, spec["draft_review"],
            spec["full_preview"], Path(spec["lead_model"]), Path(spec["action_model"]),
            spec["deep_preview"], args.quicksilver, spec["research80"])


def build(roots, cards, args, spec):
    torch.set_num_threads(1)
    package, rl, _ = native(args.source, args.runtime)
    allowed = shared_actions(package.ActionSpace("gen9vgc"))
    previous = lab85.play
    counts, records = Counter(), {}
    worker_class, label = LabelWorker, outcomes
    if args.crossed_replies or args.paired_probe or args.action_effect or args.precision:
        from .battle_finalist_matrix import MatrixWorker, outcomes as crossed_outcomes

        worker_class, label = MatrixWorker, crossed_outcomes
    if args.paired_probe:
        from .battle_finalist_probe import collect

        label = collect
    if args.action_effect:
        from functools import partial
        from .battle_action_effect_data import label as effect_label

        label = partial(effect_label, fold=args.fold)
    if args.precision:
        from functools import partial
        from .battle_precision_data import label as precision_label

        label = partial(precision_label, fold=args.fold, terminal_only=args.precision_terminal_only)
    with ExitStack() as stack:
        worker = stack.enter_context(worker_class())
        worker.call("configure", cards=cards)
        opponent_patch(stack, args, cards)

        def capture(experiment, catalog, root, seat, enemy, rival, indexed, candidate):
            frame_type = (PrecisionFrames if args.precision else EffectFrames if args.action_effect
                          else ProbeFrames if args.paired_probe else Frames)
            frames = frame_type()
            metrics = Counter()
            by_species = {ident(card["species"]): card for card in cards}
            with battle_finalists.attach(candidate.battle, rl, allowed, by_species, collector=frames, counts=metrics):
                result = previous(experiment, catalog, root, seat, enemy, rival, indexed, candidate)
            if any(value for side in result["counts"].values() for key, value in side.items()
                   if "timeout" in key or key == "bank_forfeit"):
                raise RuntimeError("A source match exceeded the normal game clock")
            records.setdefault(str(root), {})[seat] = {"frames": [
                row for frame in frames.rows.values() if (row := label(worker, frame, metrics)) is not None],
                "winner": result["winner"], "metrics": dict(metrics)}
            counts.update(metrics)
            if len(records[str(root)]) == 2:
                path = args.output / "samples" / f"{root}.json"
                save(path, records[str(root)])
                print(f"Finalists {root} {args.opponent}: {sum(len(s['frames']) for s in records[str(root)].values())}", flush=True)
            return result

        stack.enter_context(patch.object(lab85, "play", capture))
        draft_matches.evaluate(roots, cards, [args.opponent], *settings(args, spec), checkpoint=DRAFT, battle_checkpoint=None)
    return {root: digest(args.output / "samples" / f"{root}.json") for root in records}, counts


def snapshot(args, spec, cards, count):
    module = Path(__file__)
    files = (module, BRIDGE, Path(battle_finalists.__file__), SPEC, CATALOG, DRAFT / "config.json", DRAFT / "state_dict.pt",
             *(module.parent.parent / n for n in ("planning_rollout.cjs", "search.cjs", "showdown.cjs")))
    if args.crossed_replies or args.paired_probe or args.action_effect or args.precision:
        from . import battle_finalist_matrix

        files += (Path(battle_finalist_matrix.__file__), battle_finalist_matrix.BRIDGE,
                  module.parent.parent / "planning_interaction.cjs")
    if args.paired_probe or args.action_effect or args.precision:
        from . import battle_finalist_probe

        files += (Path(battle_finalist_probe.__file__),)
    if args.action_effect:
        from . import battle_action_effect_data

        files += (Path(battle_action_effect_data.__file__),)
    if args.precision:
        from . import battle_precision_data

        files += (Path(battle_precision_data.__file__),)
    result = {"policy": quicksilver80.freeze(args.ace_trainer, args.quicksilver, spec, count, False,
               [args.opponent], args.workers, cards), "label_files": {str(path): digest(path) for path in files}}
    if args.opponent == ABRA:
        result["external"] = fingerprints(args.abra_source, args.parser_source, args.parser_runtime)
    elif args.opponent == champions_lab_opponent.SEARCH:
        result["external"] = champions_lab_opponent.source_lock(args.lab_source, args.lab_runtime,
            args.quicksilver, args.ace_trainer, args.opponent)
    return result


def run(args):
    if args.output.exists() or min(args.pools, args.workers) < 1:
        raise ValueError("Use a fresh label directory and positive counts")
    cards, spec = read(CATALOG), read(SPEC)
    roots = list(range(args.seed, args.seed + args.pools))
    pools = pools_for(cards, roots)
    if any(not used_pools(cards, root).isdisjoint(pools.values()) for root in (Path("."), *args.prior_workspace)):
        raise ValueError("The finalist study requires unused development pools")
    locked = snapshot(args, spec, cards, len(roots))
    save(args.output / "registration.json", {"pools": pools, "opponent": args.opponent, "split": args.fold,
         "inputs": locked, "crossed_replies": args.crossed_replies,
         "paired_probe": args.paired_probe, "action_effect": args.action_effect, "precision": args.precision,
         "precision_terminal_only": args.precision_terminal_only,
         "api_attempts": 0})
    hashes, counts = {}, Counter()
    start = perf_counter()
    for samples, metrics in parallel(build, roots, args.workers, cards, args, spec):
        hashes.update(samples)
        counts.update(metrics)
    if pools.keys() != hashes.keys() or snapshot(args, spec, cards, len(roots)) != locked:
        raise RuntimeError("A training input changed or source matches are incomplete")
    save(args.output / "report.json", {"pools": pools, "samples": hashes, "counts": dict(counts),
         "completed_source_games": 2 * len(roots), "wall_seconds": perf_counter() - start, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ace-trainer", "quicksilver", "source", "runtime", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("abra-source", "parser-source", "parser-runtime", "lab-source", "lab-runtime"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("seed", "pools", "workers"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--fold", choices=("train", "held"), required=True)
    parser.add_argument("--opponent", choices=OPPONENTS, required=True)
    label = parser.add_mutually_exclusive_group()
    label.add_argument("--crossed-replies", action="store_true")
    label.add_argument("--paired-probe", action="store_true")
    label.add_argument("--action-effect", action="store_true")
    label.add_argument("--precision", action="store_true")
    parser.add_argument("--precision-terminal-only", action="store_true")
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.precision_terminal_only and not args.precision:
        parser.error("--precision-terminal-only requires --precision")
    run(args)
