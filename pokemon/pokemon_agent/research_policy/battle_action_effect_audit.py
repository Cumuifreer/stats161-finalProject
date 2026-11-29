"""Measure fresh-draw action selection and the variance change from shared RNG."""

import argparse
from pathlib import Path

import numpy as np

from ..draft_league import read, save
from .battle_action_effect_train import MIN_SEARCH, SCORE_MARGIN, THRESHOLD, load_panels, pool_gain
from .terminal_gate_audit import digest


def variance(row):
    values = np.asarray(row["values"], dtype=float)[..., 0]
    weight = np.asarray(row["weights"])[:, None]
    difference = values[..., 1:] - values[..., :1]
    coupled = difference.var(axis=1, ddof=1)
    independent = values.var(axis=1, ddof=1)
    uncoupled = independent[:, 1:] + independent[:, :1]
    return np.asarray([np.sum(weight * item) for item in (coupled, uncoupled)]) / difference.shape[-1]


def trials(row):
    values = np.einsum("g,gran->ran", row["weights"], np.asarray(row["values"], dtype=float))
    search = np.asarray(row["search"])
    eligible = (search.mean(0) >= -SCORE_MARGIN) & (search.min(0) >= MIN_SEARCH)
    results = {"terminal": [], "material": []}
    for seen, test in ((slice(0, 2), slice(2, 4)), (slice(2, 4), slice(0, 2))):
        table = values[seen].mean(0)
        difference = table - table[:1]
        scoring = values[test, :, 0].mean(0)
        for name, col in (("terminal", 0), ("material", 1)):
            predicted = np.where(eligible, difference[:, col], -np.inf)
            pick = int(predicted.argmax())
            if predicted[pick] < THRESHOLD:
                pick = 0
            results[name].append((pick, float(scoring[pick] - scoring[0])))
    return results


def run(args):
    _, files, counts = load_panels(args.panel)
    results = {}
    for path in args.panel:
        initial, done = [read(path / name) for name in ("registration.json", "report.json")]
        if initial["split"] != "held":
            continue
        rows, trial_results, variance_units = [], [], []
        for root in done["samples"]:
            match = read(path / "samples" / f"{root}.json")
            for game in match.values():
                for row in game["frames"]:
                    rows.append((initial["pools"][root], initial["opponent"], row))
                    trial_results.append(trials(row))
                    variance_units.append(variance(row))
        v = np.mean(variance_units, axis=0)
        results[path.name] = {"frames": len(rows),
             "variance": {"coupled": float(v[0]), "uncoupled": float(v[1]),
                          "relative_reduction": float(1. - v[0] / v[1]) if v[1] else None},
             "rules": {name: pool_gain([np.mean([gain for _, gain in trial[name]]) for trial in trial_results], rows)[0]
                       | {"changes": sum(bool(pick) for trial in trial_results for pick, _ in trial[name])}
                       for name in ("terminal", "material")}}
    if any(digest(Path(path)) != sha for path, sha in files.items()):
        raise RuntimeError("A locked comparison panel changed")
    save(args.output, {"scope": "paired simulated branches with independent selection and scoring draws",
                      "data": counts, "held": results, "source": digest(Path(__file__)), "api_attempts": 0})
    print(results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", type=Path, required=True, action="append")
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())
