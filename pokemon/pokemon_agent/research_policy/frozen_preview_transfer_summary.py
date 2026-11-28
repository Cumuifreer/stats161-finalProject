"""Verify the preregistered neural Preview transfer and plot the two scaling axes."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS, fingerprint


def transfer(runs, design):
    results = {}
    for folder in runs:
        registration = read(folder / "registration.json")
        rival = registration["opponent"]
        spec = design["cohorts"][rival]
        matches = read(folder / "matches.json")
        pools = matches["pools"]
        if (rival in results or set(pools) != {str(i) for i in range(spec["first_root"],
                    spec["first_root"] + spec["pairs"])} or pools != registration["pools"]
                or fingerprint(list(pools.values())) != spec["pool_order_sha256"]):
            raise ValueError("Transfer roster does not match the preregistered fresh pools")
        rows = {}
        records = matches["records"]
        if len(records) != len(design["arms"]) or not registration["lineup_rerank"]:
            raise ValueError("An arm is missing from the fixed lineup comparison")
        for arm, groups in records.items():
            if groups.keys() != pools.keys() or any(len(pair) != len(SEATS) or
                    {game["actor"] for game in pair} != set(SEATS) for pair in groups.values()):
                raise ValueError("Incomplete seat swap")
            games = [game for pair in groups.values() for game in pair]
            if any(g["predictor"].get("team_preview_projected") != 1 or
                   g["predictor"].get("moving_fallback") for g in games):
                raise RuntimeError("A neural arm missed its legal course actions")
            rows[arm] = matches["report"][arm] | {
                "preview_p95_ms": float(np.quantile([g["preview_ms"] for g in games], .95))}
        contrast = {}
        for width in (448, 720):
            gains = []
            lineup_audit = Counter()
            for key in pools:
                joint, frozen = ({g["actor"]: g for g in records[f"{width}-{label}"][key]}
                                 for label in ("joint", "frozen"))
                seat_gains = []
                for seat in SEATS:
                    before, after = joint[seat], frozen[seat]
                    gain = int(after["winner"] == seat) - int(before["winner"] == seat)
                    group = "different_lineup" if before["lineup"] != after["lineup"] else "same_lineup"
                    lineup_audit[group] += 1
                    lineup_audit[f"{group}_net_wins"] += gain
                    seat_gains.append(gain)
                gains.append(mean(seat_gains))
            contrast[str(width)] = {"gain": mean(gains), "paired_ci95": mean_ci(gains),
                                    "lineup_audit": dict(lineup_audit)}
        results[rival] = {"models": rows, "contrasts": contrast, "wall_seconds": matches["wall_seconds"]}
    if results.keys() != design["cohorts"].keys():
        raise ValueError("Both registered external styles must be complete")
    return results


def plot(path, fits, evaluation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"448": "11.86M", "720": "30.02M"}
    opponents = {"abra-doduo-course": "ABRA DODUO",
                 "champions-lab-search-course": "Champions Lab"}
    counts = sorted(fits)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for j, (width, label) in enumerate(names.items()):
        held = [fits[n]["models"][width]["frozen_vs_joint"] for n in counts]
        real = [item["contrasts"][width] for item in evaluation.values()]
        for axis, pos, rows in ((left, np.asarray(counts), held), (right, np.arange(len(real)), real)):
            gains = np.array([m["gain"] for m in rows])
            bounds = np.asarray([m["paired_ci95"] for m in rows]).T
            errors = np.stack((gains - bounds[0], bounds[1] - gains), axis=0).clip(min=0.)
            axis.errorbar(pos + (-1 if j == 0 else 1) * (.45 if axis is left else .09),
                          gains * 100, yerr=errors * 100, fmt="o-" if axis is left else "o",
                          label=label, capsize=4)
    for axis in (left, right):
        axis.axhline(0, color="#777777", linewidth=1)
        axis.set_ylabel("Frozen labels minus Joint labels (pp)")
        axis.grid(axis="y", alpha=.2)
    left.set_xticks(counts)
    left.set_xlabel("Distinct teacher training pools")
    left.set_title("Held terminal evaluation")
    right.set_xticks(range(len(evaluation)), [opponents[name] for name in evaluation])
    right.set_title("Full Showdown transfer · 48 teacher pools")
    right.legend(title="Parameters", loc="best")
    fig.savefig(path, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--fit", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.plot.exists():
        raise FileExistsError("Use fresh report and plot paths")
    fits = {report["train"]: report for report in map(read, args.fit)}
    evaluation = transfer(args.run, read(args.design))
    plot(args.plot, fits, evaluation)
    save(args.output, {"internal": fits, "external": evaluation, "api_attempts": 0})
