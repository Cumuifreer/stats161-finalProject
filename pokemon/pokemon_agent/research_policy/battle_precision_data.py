"""Collect early paired labels with additional three-round material estimates."""

from random import Random

import numpy as np

from ..sim import fingerprint
from .battle_finalist_probe import scenarios
from .battle_finalists import SCORE_MARGIN


FULL = 16
SHORT = 16
PILOT_FULL = 8


def screen(scores):
    mean = scores.mean(0)
    worst = scores.min(0)
    eligible = [i for i in range(1, len(mean)) if mean[i] >= -SCORE_MARGIN and worst[i] >= -.40]
    return [0, *sorted(eligible, key=mean.__getitem__, reverse=True)[:2]]


def label(worker, frame, counts, fold, *, terminal_only=False):
    turn, seat, actions, search, obs, indices, labels = frame
    choices = screen(search)
    setups, groups, weights = scenarios(labels)
    if len(choices) < 2 or not groups:
        return None
    full = PILOT_FULL if fold == "train" else FULL
    short = 0 if fold == "train" or terminal_only else SHORT
    visible = [(setup["seat"], setup["events"], setup["lineups"]) for setup in setups]
    trials = []
    for i, group in enumerate(groups):
        rng = Random(fingerprint(["early-precision-v1", visible, i]))
        trials.extend(group | {"seed": [rng.randrange(65536) for _ in range(4)],
                               "hp": .25 if j % 2 == 0 else .75, "full": j < full}
                      for j in range(full + short))
    report = worker.call("precision", setups=setups, trials=trials, options=[actions[j] for j in choices],
                         budget_ms=120_000)
    if reason := report.get("reason"):
        counts[f"precision_{reason}"] += 1
        counts["discarded_probes"] += report["pairs"]
        return None
    expected = (len(groups), full + short, len(choices), 2)
    values = np.asarray(report["outcomes"], dtype=float)
    elapsed = np.asarray(report["elapsed"], dtype=float)
    if values.shape != (len(trials), len(choices), 2) or elapsed.shape != (len(trials),):
        raise ValueError("The short and full outcomes must cover each registered trial")
    values = values.reshape(expected)
    terminal, low = values[..., 0], values[..., 1]
    if (not np.isin(terminal[:, :full], (0., .5, 1.)).all() or not np.isnan(terminal[:, full:]).all()
            or not np.isfinite(low).all() or np.any(np.abs(low) > 1)
            or not np.isfinite(elapsed).all() or np.any(elapsed < 0)):
        raise ValueError("Invalid precision outcomes or cost")
    counts["labeled_frames"] += 1
    counts["labeled_options"] += len(choices)
    counts["terminal_paths"] += len(groups) * full * len(choices)
    counts["short_only_paths"] += len(groups) * short * len(choices)
    return {"seat": seat, "turn": turn, "obs": obs.tolist(), "indices": [indices[j] for j in choices],
            "search": search[:, choices].tolist(), "weights": weights.tolist(), "groups": groups,
            "terminal": terminal[:, :full, :].tolist(), "material": low.tolist(),
            "seeds": [trial["seed"] for trial in trials],
            "elapsed_ms": elapsed.reshape(len(groups), full + short).tolist()}
