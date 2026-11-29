"""Report native lineup learning and full Showdown transfer at each capacity."""

import argparse
from pathlib import Path
from statistics import mean

from matplotlib import pyplot as plt
import numpy as np

from ..combination_preview import signature
from ..draft_last_pick import mean_ci
from ..draft_league import read, save


def training(directories):
    curves, reference = {}, None
    for directory in directories:
        config = read(directory / "config.json")
        args = {name: value for name, value in config["training_args"].items() if name not in ("anchor", "output")}
        if reference is not None and reference != args:
            raise ValueError("Capacity runs must share the fixed executor, rivals, sampling and optimization")
        reference = args
        run = read(directory / "training.json")
        totals = np.zeros(4, dtype=np.int64)
        continuation = 0
        curve = []
        for row in run["curves"]:
            if row["update"]:
                totals += np.asarray(row["by_rival"]).sum(0)
                continuation += row["learner_continuation_decisions"]
            if "held" in row:
                held = np.asarray(row["held"]["by_rival"])
                curve.append({"update": row["update"], "training": totals.tolist(), "seconds": row["elapsed_seconds"],
                              "held_by_rival": held.tolist(), "held_win_rate": held[:, 0].sum() / held.sum(),
                              "learner_continuation_decisions": continuation})
        curves[directory.name] = {"parameters": config["num_parameters"], "points": curve,
                                  "peak_cuda_mib": run["peak_cuda_allocated_bytes"] / 2**20}
    return curves


def compare(path, curves):
    run = read(path)
    registration = read(path.with_name("registration.json"))
    if registration["pools"] != run["pools"] or not registration["fixed_battle"]:
        raise ValueError("This result requires registered pools and a fixed Battle executor")
    if len(run["records"]) != sum(len(row["points"]) for row in curves.values()):
        raise ValueError("The Showdown benchmark must cover each saved update")
    groups, gains = {}, {}
    effects = {}
    for name, row in curves.items():
        results = {}
        for point in row["points"]:
            step = point["update"]
            arm = f"{name}@update-{step}"
            games = run["records"][arm]
            if games.keys() != run["pools"].keys():
                raise ValueError("Mismatched development pools")
            by_seat = {root: {game["actor"]: game for game in games[root]} for root in sorted(games)}
            if any(len(games[root]) != 2 or seats.keys() != {"p1", "p2"} for root, seats in by_seat.items()):
                raise ValueError("Missing a legal seat swap")
            rates = {root: mean(seat == game["winner"] for seat, game in seats.items())
                     for root, seats in by_seat.items()}
            if not step:
                anchor, initial = by_seat, rates
            changes = [tuple(left != right for left, right in zip(signature(g["lineup"]),
                        signature(anchor[root][seat]["lineup"]), strict=True))
                       for root, seats in by_seat.items() for seat, g in seats.items()]
            gain = {root: rates[root] - initial[root] for root in rates}
            effects[name, step] = gain
            results[str(step)] = run["report"][arm] | {
                "delta": mean(gain.values()), "delta_ci95": mean_ci(list(gain.values())),
                "bring_changes": sum(bring for bring, _ in changes), "lead_changes": sum(lead for _, lead in changes),
                "preview_p95_ms": float(np.quantile([game["preview_ms"] for seats in by_seat.values()
                                                     for game in seats.values()], .95)),
            }
        groups[name] = results
    left, right = curves
    for point in curves[left]["points"][1:]:
        step = point["update"]
        a, b = (effects[name, step] for name in (left, right))
        delta = [b[root] - a[root] for root in a]
        gains[str(step)] = {"higher_capacity_gain_difference": mean(delta), "paired_95": mean_ci(delta)}
    return registration["opponent"], {"pools": len(run["pools"]), "by_capacity": groups, "training_gain_contrast": gains,
                                      "wall_seconds": run["wall_seconds"]}


def plot(curves, matchups, output):
    labels = {"abra-doduo-course": "ABRA DODUO", "champions-lab-search-course": "Champions Lab Search"}
    fig, axes = plt.subplots(1, len(matchups) + 1, figsize=(12, 4), layout="constrained", squeeze=False)
    held, *showdown = axes[0]
    held.set(title="Native held-out lineup games", ylabel="Win rate (%)")
    for colour, (name, curve) in zip(("#127283", "#a44027"), curves.items(), strict=True):
        points = curve["points"]
        samples = [sum(point["training"]) / 1000 for point in points]
        label = f'{curve["parameters"] / 1e6:.2f}M'
        held.plot(samples, [100 * point["held_win_rate"] for point in points], color=colour, marker="o", label=label)
        for ax, (rival, results) in zip(showdown, matchups.items(), strict=True):
            stats = [results["by_capacity"][name][str(point["update"])] for point in points]
            rates = [100 * row["wins"] / row["games"] for row in stats]
            errors = [[max(0., rate - 100 * row["ci95"][0]) for rate, row in zip(rates, stats, strict=True)],
                      [max(0., 100 * row["ci95"][1] - rate) for rate, row in zip(rates, stats, strict=True)]]
            ax.errorbar(samples, rates, errors, color=colour, marker="o", capsize=3)
            ax.set(title=labels.get(rival, rival))
    for ax in axes[0]:
        ax.set(xlabel="Training lineup samples (thousands)")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    if showdown:
        bounds = [ax.get_ylim() for ax in showdown]
        for ax in showdown:
            ax.set_ylim(min(lo for lo, _ in bounds), max(hi for _, hi in bounds))
    held.legend(frameon=False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs=2, required=True)
    parser.add_argument("--matches", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curves = training(args.models)
    matchups = dict(compare(path, curves) for path in args.matches)
    save(args.output.with_suffix(".json"), {"training": curves, "showdown": matchups})
    plot(curves, matchups, args.output.with_suffix(".png"))
