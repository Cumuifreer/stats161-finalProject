"""Plot model size, training time and complete-game performance for a scaling study."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np

from ..draft_league import read, save


def read_run(path):
    setup, training = (read(path / name) for name in ("setup.json", "training.json"))
    epochs = training["epochs"]
    best = epochs[training["best_epoch"] - 1]
    subset = path / "subset.json"
    name = path.name
    return {"name": name, "parameters": setup["parameters"], "train_positions": setup["train_positions"],
            "validation_positions": setup["held_positions"],
            "learning_rate": setup["learning_rate"],
            "fraction": read(subset)["fraction_requested"] if subset.is_file() else 1.,
            "training_seconds": training["training_seconds"], "optimizer_steps": training["optimizer_steps"],
            "peak_gib": training["cuda_peak_allocated_bytes"] / 2**30,
            "weights_mib": (path / "state_dict.pt").stat().st_size / 2**20,
            "best": best, "epochs": [{k: row[k] for k in ("epoch", "seconds", "value_nll", "q_nll",
                                                          "train_loss", "optimizer_steps")} for row in epochs]}


def make_figure(runs, qualification, destination):
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
    capacity, compute, matches = axes
    current_rate = max(row["learning_rate"] for row in runs)
    colors = dict(zip((run["name"] for run in runs), plt.cm.viridis(np.linspace(.1, .88, len(runs))), strict=True))
    for fraction, marker, line in ((1., "o", "-"), (.25, "s", "--")):
        rows = [row for row in runs if row["fraction"] == fraction and row["learning_rate"] == current_rate]
        if rows:
            x = [r["parameters"] / 1e6 for r in rows]
            capacity.plot(x, [r["best"]["value_nll"] for r in rows], line, marker=marker,
                          color="#2455a4", label=f"Position value · {fraction:.0%} data")
            capacity.plot(x, [r["best"]["q_nll"] for r in rows], line, marker=marker,
                          color="#a7462d", label=f"Action value · {fraction:.0%} data")
    history = [row for row in runs if row["learning_rate"] != current_rate]
    if history:
        x = [r["parameters"] / 1e6 for r in history]
        capacity.scatter(x, [r["best"]["value_nll"] for r in history], facecolors="none",
                         edgecolors="#2455a4", label="Position · earlier LR")
        capacity.scatter(x, [r["best"]["q_nll"] for r in history], facecolors="none",
                         edgecolors="#a7462d", label="Action · earlier LR")
    capacity.set(xscale="log", xlabel="Parameters (millions)", ylabel="Held-out NLL", title="Capacity and data")
    capacity.legend(frameon=False, fontsize=8)
    for row in runs:
        label = f'{row["parameters"] / 1e6:.1f}M · {row["fraction"]:.0%}'
        style = "o-" if row["learning_rate"] == current_rate else "o:"
        compute.plot([e["seconds"] for e in row["epochs"]], [e["q_nll"] for e in row["epochs"]],
                     style, ms=3, lw=1.25, color=colors[row["name"]], label=label)
    compute.set(xlabel="Training and validation (s)", ylabel="Held-out action NLL", title="Measured compute curve")
    compute.legend(frameon=False, fontsize=8, ncols=2)
    qualified = {key.replace("\\", "/").rsplit("/", 1)[-1]: report for key, report in qualification.items()}
    for rival, color in zip(next(iter(qualified.values())), plt.cm.Dark2.colors):
        for fraction, style in ((1., "o-"), (.25, "s--")):
            rows = [(r["parameters"] / 1e6, qualified[r["name"]][rival]) for r in runs
                    if r["name"] in qualified and r["fraction"] == fraction and r["learning_rate"] == current_rate]
            if not rows:
                continue
            x, results = zip(*rows, strict=True)
            y = np.asarray([result["win_rate"] * 100 for result in results])
            bounds = np.asarray([result["interval"] for result in results]).T * 100
            matches.errorbar(x, y, yerr=np.stack((y - bounds[0], bounds[1] - y)), fmt=style, capsize=3,
                             color=color, label=f"{rival} · {fraction:.0%} data")
        for row in history:
            if row["name"] in qualified:
                result = qualified[row["name"]][rival]
                value = result["win_rate"]
                low, high = result["interval"]
                matches.errorbar([row["parameters"] / 1e6], [value * 100],
                                 yerr=[[100 * (value - low)], [100 * (high - value)]],
                                 fmt="o", mfc="white", capsize=3, color=color)
        if "Joint" in qualified:
            matches.axhline(qualified["Joint"][rival]["win_rate"] * 100, linestyle=":", color=color, alpha=.7)
    matches.set(xscale="log", xlabel="Parameters (millions)", ylabel="Complete-game win rate (%)",
                title="Paired development games\nDotted lines show Joint")
    matches.legend(frameon=False, fontsize=8)
    ticks = sorted({r["parameters"] / 1e6 for r in runs})
    for axis in (capacity, matches):
        axis.xaxis.set_major_locator(FixedLocator(ticks))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda pos, _: f"{pos:.0f}"))
        axis.xaxis.set_minor_formatter(NullFormatter())
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#777777", alpha=.17)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = sorted((read_run(path) for path in args.checkpoint), key=lambda r: (r["parameters"], r["fraction"]))
    results = read(args.qualification)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    save(output / "curve.json", {"runs": runs, "qualification_source": str(args.qualification),
                                 "qualification_wall_seconds": results["wall_seconds"], "report": results["report"]})
    make_figure(runs, results["report"], output / "scaling-curve.png")


if __name__ == "__main__":
    main()
