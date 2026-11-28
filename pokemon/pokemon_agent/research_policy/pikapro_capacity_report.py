"""Report capacity curves and pool-paired complete matches for entity policies."""

import argparse
from itertools import cycle
from pathlib import Path
from statistics import mean

from ..draft_last_pick import mean_ci
from ..draft_league import read, save


def match_report(path, models, reference, used_pools):
    match = read(path)
    pools = match["pools"]
    fingerprints = set(pools.values())
    if len(fingerprints) != len(pools) or fingerprints & used_pools:
        raise ValueError(f"Repeated evaluation pools in {path}")
    used_pools.update(fingerprints)
    if set(match["records"]) != set(models):
        raise ValueError(f"Complete-match arms differ from the training arms in {path}")

    paired_rates = {}
    for name, records in match["records"].items():
        if isinstance(records, dict):
            records = [records[str(root)] for root in pools]
        if len(records) != len(pools) or any(len(pair) != 2 or {g["actor"] for g in pair} != {"p1", "p2"} for pair in records):
            raise ValueError(f"Missing or unbalanced swap-seat matches for {name} in {path}")
        rates = [mean(g["actor"] == g["winner"] for g in pair) for pair in records]
        if match["report"][name]["wins"] != 2 * sum(rates):
            raise ValueError(f"Headlines differ from per-game outcomes for {name} in {path}")
        paired_rates[name] = rates

    by_model = {}
    for name, rates in paired_rates.items():
        metrics = match["report"][name]
        delta = [a - b for a, b in zip(rates, paired_rates[reference], strict=True)]
        by_model[name] = {"wins": metrics["wins"], "games": 2 * len(pools), "win_rate": mean(rates),
                          "win_rate_95": mean_ci(rates), "difference": mean(delta), "difference_95": mean_ci(delta),
                          "battle_p95_ms": metrics.get("p95_ms", metrics.get("clock_p95_ms", {}).get("moving")),
                          "clock_events": metrics.get("clock_events"), "execution_metrics": metrics.get("model", metrics.get("counts"))}
    return {"path": str(path), "pool_count": len(pools), "wall_seconds": match["wall_seconds"], "models": by_model}


def plot(path, fits, opponents, budget_seconds):
    from matplotlib import pyplot as plt

    figure, (learning, matches) = plt.subplots(1, 2, figsize=(10, 4.65), layout="constrained")
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    sizes = [fit["parameters"] / 1_000_000 for fit in fits.values()]
    for size, fit, color in zip(sizes, fits.values(), cycle(colors)):
        curve = fit["curves"]
        learning.plot([p["seconds"] for p in curve], [p["nll"] for p in curve], marker=".",
                      color=color, label=f"{size:.2f}M")
    if budget_seconds:
        learning.axvline(budget_seconds, color="#777777", alpha=.7, linestyle="--", linewidth=1)
    learning.set(xlabel="RTX 4090 fit time (s)", ylabel="Holdout action NLL", title="Same observations and training draws")
    learning.legend(frameon=False, ncol=2)
    for (label, opponent), color in zip(opponents.items(), cycle(colors)):
        wins = [opponent["models"][model] for model in fits]
        center = [x["win_rate"] * 100 for x in wins]
        lower = [max(0, m - x["win_rate_95"][0] * 100) for m, x in zip(center, wins)]
        upper = [max(0, x["win_rate_95"][1] * 100 - m) for m, x in zip(center, wins)]
        matches.errorbar(sizes, center, yerr=(lower, upper), label=label, marker="o", capsize=3, color=color)
    matches.set_xscale("log")
    matches.set_xticks(sizes, [f"{x:.1f}" for x in sizes])
    matches.minorticks_off()
    matches.set(xlabel="Trainable parameters (millions)", ylabel="Complete-match wins (%)", title="Fresh development pools, swap seats")
    matches.legend(loc="upper center", bbox_to_anchor=(.5, -.18), frameon=False, ncol=min(3, len(opponents)))
    for ax in (learning, matches):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--match", nargs=2, action="append", metavar=("OPPONENT", "RESULT"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    training = args.training / "report.json"
    fits = dict(sorted(read(training).items(), key=lambda arm: arm[1]["parameters"]))
    reference = next(iter(fits))
    used_pools = set()
    if len({label for label, _ in args.match}) != len(args.match):
        parser.error("Each opponent needs a unique label")
    results = {label: match_report(Path(path), fits, reference, used_pools) for label, path in args.match}
    save(args.output, {"training": str(training), "reference": reference, "opponents": results,
         "pool_count": len(used_pools), "matches": sum(n["games"] for r in results.values() for n in r["models"].values()),
         "training_seconds": sum(f["elapsed_seconds"] for f in fits.values()), "api_cost_usd": 0,
         "inference": "Showdown full matches, CPU policy, Joint draft", "stage": "development"})
    if args.figure:
        registration = read(args.training / "registration.json")
        plot(args.figure, fits, results, registration.get("selected_checkpoint_budget_seconds"))


if __name__ == "__main__":
    main()
