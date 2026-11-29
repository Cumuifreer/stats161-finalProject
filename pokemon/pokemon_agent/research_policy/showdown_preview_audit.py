"""Verify three fixed-executor Preview transfers and their training scaling curves."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS, fingerprint
from .native_preview_search import ANCHOR
from .showdown_preview_fit import load_samples
from .terminal_gate_audit import digest


OPPONENTS = {"abra-doduo-course": "ABRA DODUO", "champions-lab-search-course": "Champions Lab",
             "ezpe-score-course": "EZPE"}
WIDTHS = {"448": "11.86M", "720": "30.02M"}
COMPARISONS = {"adaptation": ("ppo-full", "joint-full"), "breadth": ("ppo-full", "ppo-core")}


def panel_signal(path, allowed):
    results = {}
    for fold, (_, _, outcomes) in load_samples(path, allowed).items():
        diff = outcomes - outcomes[..., :1]
        joint, ppo = diff[:, 0, :, 1:], diff[:, 1, :, 1:]
        direction = []
        for first, second in ((0, 1), (1, 0)):
            estimate, realized = diff[:, 1, first], diff[:, 1, second]
            best = estimate.argmax(1)
            conditional = realized[np.arange(len(best)), best].tolist()
            direction.append({"paired_mean": mean(conditional), "ci95": mean_ci(conditional),
                              "changed": int(np.count_nonzero(best))})
        results[fold] = {"equal_teacher_effects": int((joint == ppo).sum()),
                         "opposite_teacher_effects": int((joint * ppo < 0).sum()),
                         "paired_effects": joint.size, "cross_world_ppo_selection": direction}
    return results


def effects(records, high, low):
    matched = Counter()
    increments = []
    for key, group in records[high].items():
        other = {g["actor"]: g for g in records[low][key]}
        wins = []
        for game in group:
            seat = game["actor"]
            before = other[seat]
            win = int(game["winner"] == seat) - int(before["winner"] == seat)
            action = "changed" if game["lineup"] != before["lineup"] else "same"
            matched[action] += 1
            matched[f"{action}_net_wins"] += win
            wins.append(win)
        increments.append(mean(wins))
    return {"gain": mean(increments), "ci95": mean_ci(increments), "matched": dict(matched)}


def audit(paths, design):
    output = {}
    for folder in paths:
        registration, match = (read(folder / name) for name in ("registration.json", "matches.json"))
        rival = registration["opponent"]
        spec = design["cohorts"][rival]
        pools, records = match["pools"], match["records"]
        lock = registration["inputs"]["policy"]
        if (rival in output or pools != registration["pools"] or len(pools) != spec["pairs"]
                or list(pools) != list(map(str, range(spec["first_root"], spec["first_root"] + spec["pairs"])))
                or fingerprint(list(pools.values())) != spec["pool_order_sha256"]
                or list(records) != design["arms"] or not registration["lineup_rerank"]
                or Path(registration["fixed_battle"]) != ANCHOR
                or lock[str(ANCHOR)] != digest(ANCHOR)):
            raise RuntimeError("A completed run differs from the preregistered controls")
        report = {}
        for arm, groups in records.items():
            if (groups.keys() != pools.keys() or any(len(pair) != 2 or {g["actor"] for g in pair} != set(SEATS)
                                                    for pair in groups.values())):
                raise RuntimeError("A registered seat pairing was lost")
            games = [g for pair in groups.values() for g in pair]
            if any(g["predictor"].get("team_preview_projected") != 1
                   or g["predictor"].get("moving_fallback") for g in games):
                raise RuntimeError("Incomplete legal course projection")
            report[arm] = match["report"][arm] | {"preview_p95_ms": float(np.quantile(
                [game["preview_ms"] for game in games], .95))}
        anchor = design["arms"][0]
        contrasts = {width: {name: effects(records, f"{width}-{a}", f"{width}-{b}")
                            for name, (a, b) in COMPARISONS.items()} | {
                        "vs_anchor": effects(records, f"{width}-ppo-full", anchor)}
                     for width in WIDTHS}
        output[rival] = {"wins": report, "contrasts": contrasts, "wall_seconds": match["wall_seconds"]}
    if output.keys() != design["cohorts"].keys():
        raise RuntimeError("A preregistered opponent ran no complete transfer")
    return output


def plot(file, fits, live):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    counts = sorted(fits)
    for row, dimension in enumerate(("breadth", "adaptation")):
        for j, (width, label) in enumerate(WIDTHS.items()):
            key, group = (("full_minus_core", "ppo") if row == 0 else ("ppo_minus_joint", "full"))
            held = [fits[n]["models"][width][key][group] for n in counts]
            matches = [result["contrasts"][width][dimension] for result in live.values()]
            for col, reports in enumerate((held, matches)):
                centers = np.asarray([item["gain"] for item in reports])
                bounds = np.asarray([item["ci95"] for item in reports]).T
                errors = np.stack((centers - bounds[0], bounds[1] - centers)).clip(min=0)
                x = np.asarray(counts if col == 0 else list(range(len(matches))))
                axes[row, col].errorbar(x + (j - .5) * (5 if col == 0 else .15),
                                        centers * 100, yerr=errors * 100, fmt="o-" if col == 0 else "o",
                                        label=label, capsize=4)
        axes[row, 0].set_xticks(counts)
        axes[row, 1].set_xticks(range(len(live)), [OPPONENTS[name] for name in live])
        axes[row, 0].set_ylabel("Full − core menu (pp)" if row == 0 else "PPO − Joint labels (pp)")
        for axis in axes[row]:
            axis.axhline(0, color="#777777", linewidth=1)
            axis.grid(axis="y", alpha=.2)
    axes[0, 0].set_title("Held Showdown continuation")
    axes[0, 1].set_title("Full course match transfer")
    axes[1, 0].set_xlabel("Distinct training pools")
    axes[0, 1].legend(title="Parameters")
    fig.savefig(file, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "panel", "output", "plot"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("run", "fit"):
        parser.add_argument(f"--{name}", type=Path, required=True, action="append")
    args = parser.parse_args()
    if args.output.exists() or args.plot.exists():
        raise FileExistsError("Write a new audit and plot")
    allowed = np.asarray(read(ANCHOR.parent / "config.json")["action_indices"])
    fits = {item["train"]: item for item in map(read, args.fit)}
    design = read(args.design)
    if set(fits) != {32, design["train_pools"]} or any(v["held"] != design["held_pools"] for v in fits.values()):
        raise ValueError("Missing scaling or holdout configuration")
    external = audit(args.run, design)
    plot(args.plot, fits, external)
    save(args.output, {"external": external, "internal": fits, "label_signal": panel_signal(args.panel, allowed),
                       "api_attempts": 0})
