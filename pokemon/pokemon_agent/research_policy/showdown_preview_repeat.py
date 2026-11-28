"""Re-evaluate the selected Preview actions with fresh RNG and identical opponent lineups."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..game import ident
from ..joint import JointPolicy
from ..sim import SEATS, Showdown, fingerprint
from ..tactics import load_card_profiles
from .frozen_preview_distill import scores_for
from .native_preview_search import ALTERNATE, ANCHOR
from .pikapro_league import load_policy
from .pikapro_matches import LearnedCourse
from .pikapro_paired_lineups import selected_index
from .pikapro_portable import native
from .pikapro_selfplay import shared_actions
from .showdown_preview_fit import load_samples
from .showdown_preview_panel import finish
from .terminal_gate_audit import digest


def fresh_draws(row):
    rng = Random(fingerprint(["showdown-preview-rng-repeat-v1", row["draft"], row["seat"]]))
    seeds = set(map(tuple, row["seeds"]))
    draws = []
    while len(draws) < 4:
        seed = tuple(rng.randrange(65536) for _ in range(4))
        if seed not in seeds:
            draws.append(seed)
            seeds.add(seed)
    return draws


def sample(roots, cards, args):
    torch.set_num_threads(1)
    indexed = {ident(card["species"]): card for card in cards}
    catalog = {card["card_id"]: card for card in cards}
    profiles = load_card_profiles(cards, with_sets=True)
    package, rl, _ = native(args.source, args.runtime)
    allowed = shared_actions(package.ActionSpace("gen9vgc"))
    anchor, alternate = [load_policy(path, allowed, "cpu")[0] for path in (ANCHOR, ALTERNATE)]

    def learned(model):
        return LearnedCourse(rl, model, allowed, indexed, profiles, "cpu", "legacy")

    results = {}
    with Showdown() as engine:
        for root in roots:
            row = read(args.panel / "samples" / f"{root}.json")
            seat = row["seat"]
            foe = next(other for other in SEATS if other != seat)
            rosters = {who: [catalog[card] for card in row["draft"][who]] for who in SEATS}
            score = np.zeros((2, 2, len(row["lineups"])), dtype=np.float32)
            seeds = fresh_draws(row)
            for i, seed in enumerate(seeds):
                world, draw = divmod(i, 2)
                opponent = row["opposition"][world]
                for j, lineup in enumerate(row["lineups"]):
                    own = learned(anchor)
                    rival = learned(alternate) if world else JointPolicy(profiles)
                    winner = finish(engine, rosters, {seat: own, foe: rival}, {seat: lineup, foe: opponent}, list(seed))
                    score[world, draw, j] = .5 if winner is None else float(winner == seat)
            result = {"terminal": score.tolist(), "new_seeds": seeds, "original_seeds": row["seeds"]}
            save(args.output / "batches" / f"{root}.json", result)
            results[root] = score
    return results


def summarize(original, repeated, selections):
    effects = original - original[..., :1]
    replicates = repeated.mean(2)
    replicated_effects = replicates - replicates[..., :1]
    mean_effect = effects.mean(1)
    replay_effect = replicated_effects.mean(1)
    original_best = mean_effect.argmax(1)
    assessments = {}
    for name, indexes in (selections | {"original_outcomes_best": original_best}).items():
        rows = np.arange(len(indexes))
        old, new = (values[rows, indexes].tolist() for values in (mean_effect, replay_effect))
        assessments[name] = {"different_from_anchor": int(np.count_nonzero(indexes)),
                             "original": {"gain": mean(old), "ci95": mean_ci(old)},
                             "repeat": {"gain": mean(new), "ci95": mean_ci(new)}}
    worlds = {}
    for i in range(2):
        pick = effects[:, i].argmax(1)
        worlds[str(i)] = {}
        for name, j in (("same", i), ("different", 1-i)):
            paired = replicated_effects[np.arange(len(pick)), j, pick].tolist()
            worlds[str(i)][name] = {"gain": mean(paired), "ci95": mean_ci(paired)}
    return {"selections": assessments, "worlds": worlds,
            "non_anchor_pairs": int(effects[:, :, 1:].size),
            "teacher_sign_flip": int((effects[:, :, 1:] * replicated_effects[:, :, 1:] < 0).sum())}


def run(args):
    if args.output.exists() or args.workers < 1 or len(set(args.model)) != len(args.model):
        raise ValueError("Use a new repeat directory, distinct models and positive workers")
    cards = read(CATALOG)
    registered = read(args.panel / "registration.json")
    roots = list(registered["split"]["held"])
    allowed = np.asarray(read(ANCHOR.parent / "config.json")["action_indices"])
    _, _, terminal = load_samples(args.panel, allowed)["held"]
    files = (Path(__file__), ANCHOR, ALTERNATE, CATALOG, Path("package-lock.json"),
             *(Path(__file__).parent.parent / name for name in ("sim.py", "showdown.cjs", "game.py", "joint.py")),
             *(args.panel / name for name in ("registration.json", "report.json")),
             *(args.panel / "samples" / f"{root}.json" for root in roots),
             *(Path(__file__).with_name(name) for name in ("showdown_preview_panel.py", "pikapro_matches.py",
                                                          "showdown_preview_fit.py")),
             *args.model, *(path.parent / "config.json" for path in (ANCHOR, ALTERNATE, *args.model)))
    original = {str(path): digest(path) for path in files}
    save(args.output / "registration.json", {"reused_pools": registered["split"]["held"], "inputs": original,
         "scope": "same opponent and lineup, two independent RNG draws per world", "api_attempts": 0})

    start = perf_counter()
    outcomes = {}
    for chunk in parallel(sample, roots, args.workers, cards, args):
        outcomes.update(chunk)
    if outcomes.keys() != set(roots) or original != {str(path): digest(path) for path in files}:
        raise RuntimeError("A repeated run changed inputs or omitted held pools")

    torch.set_num_threads(1)
    obs, menu, _ = load_samples(args.panel, allowed)["held"]
    selections = {}
    with torch.inference_mode():
        for path in args.model:
            model, _ = load_policy(path, allowed, "cpu")
            picks = selected_index(scores_for(model.eval(), torch.from_numpy(obs), torch.from_numpy(menu)))
            selections[path.parent.name] = picks.numpy()
    report = summarize(terminal[:, 1], np.stack([outcomes[root] for root in roots]), selections)
    save(args.output / "report.json", report | {"held": len(roots), "continuations": len(roots) * 48,
         "wall_seconds": perf_counter() - start, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "panel", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True, action="append")
    run(parser.parse_args())
