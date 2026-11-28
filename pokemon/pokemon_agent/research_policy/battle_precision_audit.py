"""Estimate early action gaps using terminal draws and a three-round control variate."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS
from . import battle_precision_data
from .battle_precision_data import FULL, PILOT_FULL, SHORT
from .terminal_gate_audit import digest


MARGIN = .04
FULL_DRAWS = (2, 4, 8)
EXTRA_DRAWS = (4, 8, 16)


def unpack(row, fold, seat, *, terminal_only=False):
    n_full = FULL if fold == "held" else PILOT_FULL
    n_short = SHORT if fold == "held" and not terminal_only else 0
    weights = np.asarray(row["weights"], dtype=float)
    terminal = np.asarray(row["terminal"], dtype=float)
    material = np.asarray(row["material"], dtype=float)
    cost = np.asarray(row["elapsed_ms"], dtype=float)
    n_actions = len(row["indices"])
    shape = (len(weights), n_full + n_short, n_actions)
    seeds = row["seeds"]
    if (row["seat"] != seat or row["turn"] not in (1, 2)
            or not 2 <= len(set(row["indices"])) == n_actions <= 3
            or len(weights) != len(row["groups"]) or not len(weights)
            or not np.all(weights > 0) or not np.isclose(weights.sum(), 1.)
            or terminal.shape != (shape[0], n_full, n_actions)
            or not np.isin(terminal, (0., .5, 1.)).all()
            or material.shape != shape or not np.isfinite(material).all() or np.any(np.abs(material) > 1.)
            or cost.shape != shape[:2] or not np.isfinite(cost).all() or np.any(cost < 0)
            or len(seeds) != shape[0] * shape[1] or len(set(map(tuple, seeds))) != len(seeds)):
        raise ValueError("Malformed early precision sample or repeated seed")
    return weights, terminal[..., 1:] - terminal[..., :1], material[..., 1:] - material[..., :1], cost


def load_panels(paths):
    frames = {"train": [], "held": []}
    seen = set()
    inputs, coverage = {}, {}
    opponents = {"train": set(), "held": set()}
    for path in paths:
        reg, report = (path / name for name in ("registration.json", "report.json"))
        initial, done = read(reg), read(report)
        pools = initial["pools"]
        if (not initial["precision"] or initial["api_attempts"] or done["pools"] != pools
                or pools.keys() != done["samples"].keys() or not seen.isdisjoint(pools.values())
                or len(set(pools.values())) != len(pools) or done["completed_source_games"] != len(pools) * 2):
            raise ValueError("The precision panels need complete, distinct registered pairs")
        seen.update(pools.values())
        fold, rival = initial["split"], initial["opponent"]
        opponents[fold].add(rival)
        inputs.update({str(file): digest(file) for file in (reg, report)})
        root_wins, frame_count = [], 0
        for root, checksum in done["samples"].items():
            file = path / "samples" / f"{root}.json"
            if digest(file) != checksum:
                raise ValueError("A registered precision sample changed")
            inputs[str(file)] = checksum
            match = read(file)
            if set(match) != set(SEATS):
                raise ValueError("Each card pool needs both seats")
            root_wins.append(sum(game["winner"] == seat for seat, game in match.items()))
            for seat, game in match.items():
                if len(set(row["turn"] for row in game["frames"])) != len(game["frames"]):
                    raise ValueError("Repeated turn in the same game")
                for row in game["frames"]:
                    table = unpack(row, fold, seat)
                    frames[fold].append((pools[root], rival, table))
                    frame_count += 1
        coverage[path.name] = {"pools": pools, "rival": rival, "fold": fold, "frames": frame_count,
                               "frozen_source_wins": sum(root_wins), "source_games": len(root_wins) * 2,
                               "frozen_source_ci95": mean_ci([x / 2 for x in root_wins]), **done["counts"],
                               "wall_seconds": done["wall_seconds"]}
    if not all(frames.values()) or opponents["train"] & opponents["held"]:
        raise ValueError("Pilot and held scenarios must cover disjoint rival policies")
    return frames, inputs, coverage


def coefficient(pilot):
    """Fit within-scenario covariance. Average across each frame's alternatives."""
    by_pool = defaultdict(list)
    for pool, _, (weights, terminal, material, _) in pilot:
        low = material[:, :terminal.shape[1]]
        a = terminal - terminal.mean(axis=1, keepdims=True)
        b = low - low.mean(axis=1, keepdims=True)
        by_pool[pool].append(np.asarray([weights @ (left * right).mean(axis=(1, 2))
                                         for left, right in ((a, b), (a, a), (b, b))]))
    covariance, high_var, low_var = np.mean([np.mean(rows, axis=0) for rows in by_pool.values()], axis=0)
    alpha = float(covariance / low_var) if low_var > 0 else 0.
    return {"alpha": alpha, "groups": len(by_pool), "frames": len(pilot),
            "within_scenario_correlation": float(covariance / np.sqrt(high_var * low_var))
            if high_var > 0 and low_var > 0 else 0.}


def score(table, alpha):
    weights, terminal, material, cost = table
    high = np.einsum("g,gda->da", weights, terminal)
    low = np.einsum("g,gda->da", weights, material)
    reference = high[8:].mean(0)
    estimated = {f"terminal{n}": (high[:n].mean(0), float(cost[:, :n].sum())) for n in FULL_DRAWS}
    costly = low[:4].mean(0)
    for n in EXTRA_DRAWS:
        cheap = np.concatenate((low[:4], low[FULL:FULL+n])).mean(0)
        estimated[f"terminal4_short{n}"] = (estimated["terminal4"][0] + alpha * (cheap - costly),
                                           estimated["terminal4"][1] + float(cost[:, FULL:FULL+n].sum()))
    result = {}
    for arm, (prediction, elapsed) in estimated.items():
        pick = int(prediction.argmax())
        switched = prediction[pick] >= MARGIN
        result[arm] = {"mse": float(np.mean((prediction - reference) ** 2)),
                       "decision_gain": float(reference[pick]) if switched else 0.,
                       "changes": int(switched), "ms": elapsed}
    return result


def groups(rows, metric):
    grouped = defaultdict(list)
    for pool, _, value in rows:
        grouped[pool].append(value[metric])
    return {pool: mean(values) for pool, values in grouped.items()}


def paired(left, right, metric):
    initial, candidate = groups(left, metric), groups(right, metric)
    if initial.keys() != candidate.keys():
        raise ValueError("Paired comparison lost a pool")
    difference = [candidate[pool] - value for pool, value in initial.items()]
    return {"difference": mean(difference), "ci95": mean_ci(difference)}


def summarize(rows):
    arms = {key: [(pool, opponent, values[key]) for pool, opponent, values in rows] for key in rows[0][2]}
    primary = ("terminal8", "terminal4_short8")
    return {"arms": {name: {**{metric: mean(groups(data, metric).values()) for metric in ("mse", "decision_gain")},
                           "gain_ci95": mean_ci(list(groups(data, "decision_gain").values())),
                           "changes": sum(row["changes"] for _, _, row in data),
                           "work_p50_ms": float(np.quantile([row["ms"] for _, _, row in data], .50)),
                           "work_p95_ms": float(np.quantile([row["ms"] for _, _, row in data], .95)),
                           "frames": len(data), "pools": len(groups(data, "mse"))}
                    for name, data in arms.items()},
            "paired": {f"{b}_vs_{a}": {metric: paired(arms[a], arms[b], metric)
                                       for metric in ("mse", "decision_gain", "ms")}
                       for a, b in (("terminal2", "terminal4"), ("terminal4", "terminal8"),
                                    ("terminal4", "terminal4_short8"), primary)}}


def repeatability(frames):
    estimates = {n: [] for n in FULL_DRAWS}
    for pool, rival, (weights, terminal, _, _) in frames:
        values = np.einsum("g,gda->da", weights, terminal)
        for n in estimates:
            first, second = values[:n].mean(0), values[8:8+n].mean(0)
            estimates[n].append((pool, rival, {"signal": float(np.mean(first * second)),
                                               "noise": float(.5 * np.mean((first - second) ** 2))}))
    summaries = {}
    for n, records in estimates.items():
        summaries[str(n)] = {}
        for metric in ("signal", "noise"):
            sample = list(groups(records, metric).values())
            summaries[str(n)][metric] = {"mean": mean(sample), "ci95": mean_ci(sample)}
    return {"draws_per_half": summaries, "eight_vs_two_noise": paired(estimates[2], estimates[8], "noise")}


def run(args):
    if args.output.exists():
        raise ValueError("Use a fresh precision report")
    frames, inputs, coverage = load_panels(args.panel)
    inputs[str(Path(__file__))] = digest(Path(__file__))
    data_path = Path(battle_precision_data.__file__)
    inputs[str(data_path)] = digest(data_path)
    pilot = coefficient(frames["train"])
    measured = [(pool, opponent, score(frame, pilot["alpha"])) for pool, opponent, frame in frames["held"]]
    by_opponent = {rival: summarize([row for row in measured if row[1] == rival])
                   for rival in sorted({row[1] for row in measured})}
    report = summarize(measured)
    if any(digest(Path(path)) != checksum for path, checksum in inputs.items()):
        raise RuntimeError("A precision comparison input changed")
    result = {"scope": "independent simulator terminal selection on new development pools",
              "fixed_primary_comparison": "terminal4_short8 vs terminal8",
              "held_reference": "last eight terminal draws outside selection",
              "pilot": pilot, "cohorts": coverage, "inputs": inputs,
              "repeatability": repeatability(frames["held"]),
              "by_opponent": by_opponent, "held": report, "api_attempts": 0}
    save(args.output, result)
    print(pilot, report["arms"], report["paired"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", type=Path, required=True, action="append")
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())
