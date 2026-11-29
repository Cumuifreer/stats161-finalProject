"""Collect matched terminal and immediate material outcomes for each confirmed action."""

import numpy as np

from .battle_finalist_probe import draws, scenarios

WIDTH = 5


def label(worker, frame, counts, fold):
    turn, seat, actions, search, obs, indices, labels = frame
    if not 2 <= len(actions) <= WIDTH:
        raise ValueError("The frozen final menu must have two to five options")
    setups, groups, weights = scenarios(labels)
    if not groups:
        return None
    repeats = 2 if fold == "train" else 4
    seeds = draws(setups, "public-action-effect-v1", repeats)
    trials = [group | seed for group in groups for seed in seeds]
    report = worker.call("action-effect", setups=setups, options=actions, trials=trials, budget_ms=120_000)
    counts["evaluated_continuations"] += report["pairs"] * len(actions)
    if reason := report.get("reason"):
        counts[f"effect_{reason}"] += 1
        return None
    table = np.asarray(report["outcomes"], dtype=float)
    if (table.shape != (len(trials), len(actions), 2)
            or not np.isin(table[..., 0], (0., .5, 1.)).all()
            or not np.isfinite(table[..., 1]).all() or np.any(np.abs(table[..., 1]) > 1.)):
        raise ValueError("Invalid completed action effects")
    counts["usable_continuations"] += report["pairs"] * len(actions)
    counts["labeled_frames"] += 1
    counts["labeled_options"] += len(actions)
    return {"turn": turn, "seat": seat, "obs": obs.tolist(), "indices": indices, "actions": actions,
            "search": search.tolist(), "worlds": [setup["lineups"] for setup in setups], "groups": groups,
            "weights": weights.tolist(), "seeds": seeds,
            "values": table.reshape(len(groups), repeats, len(actions), 2).tolist()}
