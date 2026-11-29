"""Evaluate finalist choices across fresh simulation draws and crossed continuations."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS
from .battle_finalist_fit import MAX_OPTIONS
from .battle_finalist_matrix import CONTROLLERS
from .battle_finalists import SCORE_MARGIN
from .terminal_gate_audit import digest


RULES = ("search_margin", "weighted_mean", "all_controllers", "all_replies")
DRAW_SPLITS = ((0, 2), (2, 0))


def load_panel(path, seen):
    registration = read(path / "registration.json")
    report = read(path / "report.json")
    pools = registration["pools"]
    if (not registration["crossed_replies"] or pools != report["pools"]
            or pools.keys() != report["samples"].keys()
            or len(set(pools.values())) != len(pools) or not seen.isdisjoint(pools.values())
            or report["completed_source_games"] != 2 * len(pools)):
        raise ValueError("The crossed panel must be complete and use distinct registered pools")
    seen.update(pools.values())
    samples = {}
    for root, checksum in report["samples"].items():
        file = path / "samples" / f"{root}.json"
        if digest(file) != checksum:
            raise ValueError(f"Crossed sample changed at {root}")
        match = read(file)
        if set(match) != set(SEATS):
            raise ValueError(f"Crossed sample missing a seat at {root}")
        for seat, record in match.items():
            if not all(row["seat"] == seat for row in record["frames"]):
                raise ValueError(f"Crossed sample uses the wrong seat at {root}")
        samples[root] = match
    return registration, report, samples


def paired_effects(frame):
    n = len(frame["indices"])
    avg = np.asarray(frame["mean_search"], dtype=float)
    low = np.asarray(frame["worst_search"], dtype=float)
    if (not 2 <= len(set(frame["indices"])) == n <= MAX_OPTIONS or len(frame["moves"]) != n
            or any(x.shape != (n,) or not np.isfinite(x).all() or x[0] != 0 for x in (avg, low))
            or not frame["worlds"]):
        raise ValueError("Invalid crossed finalist menu")
    eligible = (avg >= -SCORE_MARGIN) & (low >= -.40)
    weights, differences = [], []
    for world in frame["worlds"]:
        weight = np.asarray(world["weights"], dtype=float)
        terminal = np.asarray(world["terminal"], dtype=float)
        if (not 1 <= len(weight) <= 3 or not np.isfinite(weight).all() or np.any(weight <= 0)
                or len(world["replies"]) != len(weight) or len(world["reply_indices"]) != len(weight)
                or len(set(map(tuple, world["seeds"]))) != 4
                or terminal.shape != (n, len(weight), len(CONTROLLERS), 4)
                or not np.isin(terminal, (0., .5, 1.)).all()):
            raise ValueError("Invalid crossed terminal table")
        weights.extend(weight / weight.sum() / len(frame["worlds"]))
        differences.append(terminal - terminal[:1])
    return np.concatenate(differences, axis=1), np.asarray(weights), eligible, avg


def choose(values, weights, eligible, avg):
    by_reply = values.mean(axis=(2, 3))
    by_controller = np.einsum("r,arc->ac", weights, values.mean(axis=3))
    objective = by_controller.mean(axis=1)
    first = max((i for i in np.flatnonzero(eligible) if i), key=lambda i: avg[i], default=0)
    return {
        "search_margin": int(first),
        "weighted_mean": int(np.where(eligible, objective, -np.inf).argmax()),
        "all_controllers": int(np.where(eligible & (by_controller >= 0).all(axis=1), objective, -np.inf).argmax()),
        "all_replies": int(np.where(eligible & (by_reply >= 0).all(axis=1), objective, -np.inf).argmax()),
    }


def score(frame):
    values, weights, eligible, avg = paired_effects(frame)
    results = {}
    for select, test in DRAW_SPLITS:
        selector = values[..., select:select+2]
        evaluation = values[..., test:test+2]
        fitted = np.einsum("r,arc->a", weights, selector.mean(axis=3)) / len(CONTROLLERS)
        independent = np.einsum("r,arc->ac", weights, evaluation.mean(axis=3))
        for rule, pick in choose(selector, weights, eligible, avg).items():
            results.setdefault(rule, []).append((pick, float(fitted[pick]), independent[pick].tolist()))
    return results, bool(eligible[1:].any())


def summarize(blocks):
    output = {}
    for rule in RULES:
        pool_gains, pool_fitted = [], []
        outcomes = Counter()
        controllers = []
        no_coverage = 0
        for frames in blocks.values():
            if not frames:
                no_coverage += 1
                continue
            cases = [case for frame in frames for case in frame[rule]]
            independent = [mean(values) for _, _, values in cases]
            pool_gains.append(mean(independent))
            pool_fitted.append(mean(fitted for _, fitted, _ in cases))
            controllers.append(np.mean([values for _, _, values in cases], axis=0))
            for (pick, _, values), gain in zip(cases, independent, strict=True):
                outcomes["opportunities"] += 1
                if pick != 0:
                    outcomes["changes"] += 1
                    outcomes["advantage" if gain > 0 else "harm" if gain < 0 else "neutral"] += 1
                    outcomes["no_controller_harm"] += all(x >= 0 for x in values)
        output[rule] = {"pools_with_frames": len(pool_gains), "pools_without_frames": no_coverage,
                        "same_draw_gain": mean(pool_fitted) if pool_fitted else None,
                        "fresh_draw_gain": mean(pool_gains) if pool_gains else None,
                        "paired_pool_ci95": mean_ci(pool_gains),
                        "fresh_gain_by_controller": np.mean(controllers, axis=0).tolist() if controllers else [],
                        "counts": dict(outcomes)}
    return output


def audit(args):
    if args.output.exists():
        raise ValueError("Use a fresh audit output")
    paths = {str(path): digest(path / "registration.json") for path in args.panel}
    method = digest(Path(__file__))
    by_fold = {"train": {}, "held": {}}
    cohorts, fold_sources = {}, {"train": set(), "held": set()}
    seen = set()
    save(args.output / "registration.json", {"study": "offline conditional value, not match win rate",
         "cohorts": paths, "method_sha256": method, "search_gate": [-SCORE_MARGIN, -.40],
         "rules": RULES, "draw_splits": DRAW_SPLITS, "controller_order": CONTROLLERS, "api_attempts": 0})
    for path in args.panel:
        registration, report, matches = load_panel(path, seen)
        fold, source = registration["split"], registration["opponent"]
        fold_sources[fold].add(source)
        blocks, coverage, execution = {}, Counter(), Counter()
        for root, match in matches.items():
            frames = []
            for seat, record in match.items():
                execution["source_wins"] += record["winner"] == seat
                for row in record["frames"]:
                    values, eligible = score(row)
                    coverage["frames"] += 1
                    coverage["eligible_alternative"] += eligible
                    frames.append(values)
            blocks[registration["pools"][root]] = frames
        by_fold[fold].update(blocks)
        cohorts[path.name] = {"split": fold, "opponent": source, "pools": len(matches),
                              "source_games": report["completed_source_games"], "source_wins": execution["source_wins"],
                              "counts": report["counts"], "coverage": dict(coverage), "rules": summarize(blocks),
                              "wall_seconds": report["wall_seconds"], "report_sha256": digest(path / "report.json")}
    if fold_sources["train"] & fold_sources["held"]:
        raise ValueError("Held opponent policies overlap the training split")
    if digest(Path(__file__)) != method or any(digest(path / "registration.json") != paths[str(path)]
                                                for path in args.panel):
        raise ValueError("An audit input changed")
    save(args.output / "report.json", {"cohorts": cohorts, "folds": {k: summarize(v) for k, v in by_fold.items()},
         "registered_pools": len(seen), "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())
