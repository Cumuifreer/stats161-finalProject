"""Test paired terminal budget allocation using independent scoring draws."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS
from .battle_finalist_probe import DRAW_COUNT, supports
from .terminal_gate_audit import digest


ARMS = ("always_alternative", "one_per_scenario", "balanced", "adaptive")
SPLITS = (([0, 1, 2, 3], [4, 5]), ([5, 4, 3, 2], [1, 0]))


def allocate(table, weights):
    """Spend the second pass where another draw most reduces estimated variance."""
    used = np.ones(len(weights), dtype=np.int32)
    total = table[:, 0].copy()
    squares = total**2
    for _ in used:
        size = used + 1
        # A neutral prior of one draw with unit second moment.
        variance = (squares + 1) / size - (total / size)**2
        utility = weights**2 * variance / (size * (size + 1))
        if not (used < table.shape[1]).any():
            raise ValueError("A continuation schedule has fewer draws than requested")
        best = np.where(used < table.shape[1], utility, -np.inf).argmax()
        result = table[best, used[best]]
        used[best] += 1
        total[best] += result
        squares[best] += result**2
    return total / used, used


def validate(frame):
    effects = np.asarray(frame["effects"], dtype=float)
    weights = np.asarray(frame["weights"], dtype=float)
    elapsed = np.asarray(frame["pair_ms"], dtype=float)
    groups = frame["scenarios"]
    if (not 2 <= len(weights) <= 8 or len(groups) != len(weights)
            or effects.shape != elapsed.shape or effects.shape != (len(weights), DRAW_COUNT)
            or not np.isfinite(elapsed).all() or np.any(elapsed < 0)
            or not np.isin(effects, (-1., -.5, 0., .5, 1.)).all()
            or not np.isfinite(weights).all() or not (weights > 0).all() or not np.isclose(weights.sum(), 1)
            or len({tuple(draw["seed"]) for draw in frame["seeds"]}) != DRAW_COUNT):
        raise ValueError("Invalid paired probe label")
    return effects, weights, groups, elapsed


def score(frame):
    table, weights, groups, costs = validate(frame)
    trials = {}
    for source, target in SPLITS:
        sample = table[:, source]
        elapsed = costs[:, source]
        allocated, used = allocate(sample, weights)
        actual = float(weights @ table[:, target].mean(axis=1))
        trials.setdefault("always_alternative", []).append((actual, True, 0, 0., actual))
        for arm, estimate, n in (("one_per_scenario", sample[:, 0], np.ones(len(weights), dtype=int)),
                                 ("balanced", sample[:, :2].mean(1), np.full(len(weights), 2)),
                                 ("adaptive", allocated, used)):
            accept = supports(estimate, groups, weights)
            spend = float(np.where(np.arange(elapsed.shape[1]) < n[:, None], elapsed, 0).sum())
            trials.setdefault(arm, []).append((actual if accept else 0., accept, int(n.sum()), spend, actual))
    return trials


def aggregate(by_pool):
    output = {}
    for arm in ARMS:
        per_pool = []
        counts = Counter()
        cost = []
        for frames in by_pool.values():
            if not frames:
                continue
            cases = [case for frame in frames for case in frame[arm]]
            per_pool.append(mean(case[0] for case in cases))
            for gain, accept, draws, ms, actual in cases:
                counts["opportunities"] += 1
                counts["terminal_pairs_used"] += draws
                counts["switch"] += accept
                counts["switch_help"] += accept and actual > 0
                counts["switch_harm"] += accept and actual < 0
                counts["switch_tie"] += accept and actual == 0
                cost.append(ms)
        output[arm] = {"label_gain": mean(per_pool) if per_pool else None,
                       "card_pool_ci95": mean_ci(per_pool), "counts": dict(counts),
                       "pools_with_labels": len(per_pool), "pools": len(by_pool),
                       "measured_label_work_p95_ms": float(np.quantile(cost, .95)) if cost else None}
    if output["balanced"]["counts"].get("terminal_pairs_used") != output["adaptive"]["counts"].get("terminal_pairs_used"):
        raise ValueError("The compared allocation rules did not receive the same compute")
    return output


def evaluate(args):
    if args.output.exists():
        raise ValueError("Choose a new audit location")
    method = Path(__file__)
    lock = {str(path): digest(path) for path in (method, *(p / "registration.json" for p in args.panel))}
    save(args.output / "registration.json", {"inputs": lock, "arms": ARMS, "splits": SPLITS,
                                             "scope": "independent simulated continuations"})
    roots, seen = {"train": {}, "held": {}}, set()
    outputs, families = {}, defaultdict(set)
    for path in args.panel:
        initial, done = (read(path / name) for name in ("registration.json", "report.json"))
        pools = initial["pools"]
        if (not initial["paired_probe"] or pools != done["pools"] or pools.keys() != done["samples"].keys()
                or not seen.isdisjoint(pools.values()) or len(pools) != len(set(pools.values()))
                or done["completed_source_games"] != 2 * len(pools)):
            raise ValueError("Use complete, distinct registered cohorts")
        seen.update(pools.values())
        stage, opponent = initial["split"], initial["opponent"]
        families[stage].add(opponent)
        by_pool = {}
        for seed, checksum in done["samples"].items():
            file = path / "samples" / f"{seed}.json"
            if digest(file) != checksum:
                raise ValueError("A probe sample changed")
            match = read(file)
            if set(match) != set(SEATS):
                raise ValueError("Both seats are required")
            by_pool[pools[seed]] = [score(frame) for seat in match.values() for frame in seat["frames"]]
        roots[stage].update(by_pool)
        outputs[path.name] = {"split": stage, "opponent": opponent, "registration_counts": done["counts"],
                              "complete_source_games": done["completed_source_games"], "wall_seconds": done["wall_seconds"],
                              "labels": aggregate(by_pool), "report_sha256": digest(path / "report.json")}
    if families["train"] & families["held"]:
        raise ValueError("Training and held source policies must be disjoint")
    if any(digest(Path(path)) != checksum for path, checksum in lock.items()):
        raise ValueError("The probe audit inputs changed")
    save(args.output / "report.json", {"cohorts": outputs, "folds": {k: aggregate(v) for k, v in roots.items()},
         "pools": len(seen), "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())
