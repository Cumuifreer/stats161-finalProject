"""Paired terminal probes on a single alternative from the confirmed public menu."""

from random import Random
from time import perf_counter

import numpy as np

from ..sim import fingerprint
from .battle_finalists import SCORE_MARGIN


# Each scenario contains one public world, one reply, and one continuation policy.
# Keep two execution styles represented in both collection and match testing.
STYLES = (0, 3)
DRAW_COUNT = 6
PROBE_MARGIN = .125


def alternative(scores):
    avg, low = scores.mean(0), scores.min(0)
    return max((i for i in range(1, len(avg)) if avg[i] >= -SCORE_MARGIN and low[i] >= -.40),
               key=lambda i: avg[i], default=0)


def scenarios(labels):
    setups, groups, mass = [], [], []
    worlds = labels[:2]
    for i, (setup, replies, odds) in enumerate(worlds):
        setups.append(setup)
        top = sorted(range(len(odds)), key=odds.__getitem__, reverse=True)[:2]
        total = sum(odds[j] for j in top)
        for j in top:
            for style in STYLES:
                groups.append({"world": i, "reply": replies[j], "style": style})
                mass.append(odds[j] / (total * len(worlds) * len(STYLES)))
    return setups, groups, np.asarray(mass)


def draws(setups, domain, count):
    visible = [(setup["seat"], setup["events"], setup["lineups"]) for setup in setups]
    rng = Random(fingerprint([domain, visible]))
    return [{"seed": [rng.randrange(65536) for _ in range(4)], "hp": .25 if d % 2 == 0 else .75} for d in range(count)]


def collect(worker, frame, counts):
    turn, seat, actions, scores, obs, indices, labels = frame
    choice = alternative(scores)
    if not choice:
        return None
    setups, groups, weights = scenarios(labels)
    if not groups:
        return None
    seeds = draws(setups, "public-finalist-offline-probe-v1", DRAW_COUNT)
    trials = [scenario | rng for scenario in groups for rng in seeds]
    options = [actions[0], actions[choice]]
    report = worker.call("probe", setups=setups, options=options, trials=trials, budget_ms=120_000)
    counts["terminal_pairs"] += report["pairs"]
    if "reason" in report:
        counts["probe_" + report["reason"]] += 1
        return None
    counts["labeled_frames"] += 1
    return {"seat": seat, "turn": turn, "obs": obs.tolist(), "indices": [indices[i] for i in (0, choice)],
            "actions": options, "search": scores[:, choice].tolist(), "setups": setups,
            "scenarios": groups, "weights": weights.tolist(), "seeds": seeds,
            "effects": np.asarray(report["outcomes"]).reshape(len(groups), DRAW_COUNT).tolist(),
            "pair_ms": np.asarray(report["elapsed"]).reshape(len(groups), DRAW_COUNT).tolist()}


def supports(values, groups, weights):
    weighted = float(weights @ values)
    if weighted < PROBE_MARGIN:
        return False
    for field in ("world", "style"):
        modes = {row[field] for row in groups}
        if any(sum(w * value for w, value, row in zip(weights, values, groups, strict=True)
                   if row[field] == mode) < -1e-9 for mode in modes):
            return False
    return True


class TerminalProbe:
    def __init__(self, worker, *, act):
        self.worker = worker
        self.act = act

    def __call__(self, actions, scores, labels, deadline, counts):
        choice = alternative(scores)
        if not choice:
            return 0
        setups, groups, weights = scenarios(labels)
        remaining_ms = (deadline - perf_counter()) * 1000 - 40
        if not groups or remaining_ms < 240:
            counts["probe_no_budget"] += 1
            return 0
        seeds = draws(setups, "public-finalist-match-probe-v1", 2)
        trials = [scenario | seeds[(i // len(STYLES)) % 2] for i, scenario in enumerate(groups)]
        counts["probe_attempts"] += 1
        report = self.worker.call("probe", setups=setups, options=[actions[0], actions[choice]], trials=trials,
                                  budget_ms=min(840., remaining_ms))
        counts["probe_pairs"] += report["pairs"]
        if "reason" in report:
            counts["probe_" + report["reason"]] += 1
            return 0
        counts["probe_complete"] += 1
        if supports(np.asarray(report["outcomes"]), groups, weights):
            counts["probe_supports"] += 1
            return choice if self.act else 0
        return 0
