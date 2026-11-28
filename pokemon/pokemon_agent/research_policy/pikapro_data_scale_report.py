"""Report same-model effects of roster coverage and rollout budget."""

import argparse
from pathlib import Path
from statistics import mean

from matplotlib import pyplot as plt

from ..draft_last_pick import mean_ci
from ..draft_league import read, save


POPULATIONS = (1537, 12289)
ANCHOR = "pikapro-imitation-masked-v1"
COMPARISONS = (("population_at_180", "12289-180", "1537-180"),
               ("population_at_720", "12289-720", "1537-720"),
               ("updates_at_1537", "1537-720", "1537-180"),
               ("updates_at_12289", "12289-720", "12289-180"))


def arm_names():
    table = {"anchor": ANCHOR}
    for count in POPULATIONS:
        table[f"{count}-180"] = f"pikapro-league-scaled-{count}-early-v1"
        table[f"{count}-720"] = f"pikapro-league-scaled-{count}-v1"
    return table


def training(checkpoints):
    reports, configs = {}, {}
    for count in POPULATIONS:
        folder = checkpoints / f"pikapro-league-scaled-{count}-v1"
        config = read(folder / "config.json")
        if config["training_population"] != count:
            raise ValueError("The model directory does not match its training population")
        configs[count] = config
        run = read(folder / "training.json")
        curve = {}
        for row in run["curves"]:
            if "held" not in row:
                continue
            outcomes, _, truncated, decisions = map(sum, zip(*row["league_totals"], strict=True))
            curve[row["update"]] = {"seconds": row["elapsed_seconds"], "terminated": outcomes, "truncated": truncated,
                                    "learner_decisions": decisions, "held_wins": [test["wins"] for test in row["held"]]}
        reports[str(count)] = {"peak_cuda_mib": run["peak_cuda_allocated_bytes"] / 2**20,
                               "parameters": config["num_parameters"], "curve": curve}
    left, right = configs.values()
    for key in ("locked", "network", "action_indices"):
        if left[key] != right[key]:
            raise ValueError(f"Common inputs changed between training arms: {key}")
    if reports[str(POPULATIONS[0])]["curve"][0]["held_wins"] != reports[str(POPULATIONS[1])]["curve"][0]["held_wins"]:
        raise ValueError("The two policies must have an identical diagnostic starting point")
    return reports


def compare(path):
    run, table = read(path), arm_names()
    if set(table.values()) != run["records"].keys():
        raise ValueError("Unexpected benchmark arms")
    effects, arms, scores = {}, {}, {}
    for alias, name in table.items():
        records = run["records"][name]
        if len(records) != len(run["pools"]) or any(len(pair) != 2 or {g["actor"] for g in pair} != {"p1", "p2"}
                                                 for pair in records):
            raise ValueError("Missing a paired outcome in the development run")
        scores[alias] = [mean(g["actor"] == g["winner"] for g in pair) for pair in records]
        arms[alias] = run["report"][name]
    for label, candidate, control in (*COMPARISONS, *((f"{alias}_vs_anchor", alias, "anchor") for alias in table if alias != "anchor")):
        advantage = [a - b for a, b in zip(scores[candidate], scores[control], strict=True)]
        effects[label] = {"difference": mean(advantage), "paired_95": mean_ci(advantage)}
    return run["opponent"], {"arms": arms, "effects": effects, "wall_seconds": run["wall_seconds"],
                             "pools": len(run["pools"])}


def plot(outcomes, curves, path):
    fig, axes = plt.subplots(1, len(outcomes), figsize=(9.6, 4.3), layout="constrained", squeeze=False, sharey=True)
    names = {"joint": "Joint", "forecast-replies": "Forecast-replies"}
    for ax, (opponent, body) in zip(axes[0], outcomes.items(), strict=True):
        anchor = body["arms"]["anchor"]
        ax.axhline(100 * anchor["wins"] / anchor["games"], linestyle="--", color="#686161", linewidth=1,
                   label="Supervised start")
        for colour, count in zip(("#136f84", "#ae5039"), POPULATIONS, strict=True):
            stats = [body["arms"][f"{count}-{update}"] for update in (180, 720)]
            actions = [curves[str(count)]["curve"][step]["learner_decisions"] / 1e6 for step in (180, 720)]
            values = [100 * row["wins"] / row["games"] for row in stats]
            low = [v - 100 * row["win_rate_95"][0] for v, row in zip(values, stats, strict=True)]
            high = [100 * row["win_rate_95"][1] - v for v, row in zip(values, stats, strict=True)]
            ax.errorbar(actions, values, [low, high], color=colour, marker="o", capsize=3, label=f"{count:,} draft pools")
        ax.set(title=f"Against {names.get(opponent, opponent)}", xlabel="Learner decisions (millions)")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0][-1].legend(loc="best", frameon=False)
    axes[0][0].set_ylabel("Showdown win rate (%)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--showdown", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curves = training(args.checkpoints)
    matchups = dict(compare(path) for path in args.showdown)
    save(args.output.with_suffix(".json"), {"training": curves, "matchups": matchups})
    plot(matchups, curves, args.output.with_suffix(".png"))
