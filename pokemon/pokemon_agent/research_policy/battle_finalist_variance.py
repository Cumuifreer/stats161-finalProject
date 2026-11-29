"""Measure which simulation axes change eligible paired outcomes on training pools."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..draft_league import save
from .battle_finalist_matrix_audit import load_panel, paired_effects
from .terminal_gate_audit import digest


AXES = ("public_world", "foe_reply", "own_continuation", "foe_continuation", "controller_interaction", "random_draw_and_hp")


def components(values, weights, world_sizes):
    """Weighted law of total variance with a balanced 2x2 controller factorial."""
    expected = values.mean(axis=-1)
    reply_mean = expected.mean(axis=1)
    grand_mean = weights @ reply_mean
    by_world, within_world = 0., 0.
    start = 0
    for size in world_sizes:
        piece = slice(start, start + size)
        mass = weights[piece].sum()
        center = (weights[piece] @ reply_mean[piece]) / mass
        by_world += mass * (center - grand_mean)**2
        within_world += weights[piece] @ (reply_mean[piece] - center)**2
        start += size
    styles = expected.reshape(-1, 2, 2)
    own = styles.mean(axis=2) - reply_mean[:, None]
    foe = styles.mean(axis=1) - reply_mean[:, None]
    joint = styles - reply_mean[:, None, None] - own[:, :, None] - foe[:, None, :]
    random = values.var(axis=-1).mean(axis=1)
    result = np.asarray((by_world, within_world, weights @ (own**2).mean(axis=1),
                         weights @ (foe**2).mean(axis=1), weights @ (joint**2).mean(axis=(1, 2)),
                         weights @ random))
    if not np.isclose(result.sum(), weights @ ((values - grand_mean)**2).mean(axis=(1, 2))):
        raise ValueError("Conditional variances did not sum to the paired variance")
    return result


def report(args):
    source = {}
    seen = set()
    for path in args.panel:
        registration, _, matches = load_panel(path, seen)
        if registration["split"] != "train":
            raise ValueError("Budget allocation diagnostics require training cohorts")
        groups = defaultdict(dict)
        for root, match in matches.items():
            for seat in match.values():
                for frame in seat["frames"]:
                    values, weights, gate, _ = paired_effects(frame)
                    widths = [len(world["weights"]) for world in frame["worlds"]]
                    stage = "turn_1_2" if frame["turn"] <= 2 else "turn_3_5" if frame["turn"] <= 5 else "turn_6_plus"
                    for alternative in np.flatnonzero(gate[1:])+1:
                        contribution = components(values[alternative], weights, widths)
                        for group in ("all", stage):
                            groups[group].setdefault(root, []).append(contribution)
        results = {}
        for group, pools in groups.items():
            averaged = np.asarray([np.mean(rows, axis=0) for rows in pools.values()])
            overall = averaged.mean(axis=0)
            fraction = overall / overall.sum() if overall.sum() > 0 else np.zeros_like(overall)
            results[group] = {"pools": len(pools), "alternatives": sum(len(x) for x in pools.values()),
                              "mean_variance": dict(zip(AXES, overall.tolist(), strict=True)),
                              "fraction": dict(zip(AXES, fraction.tolist(), strict=True))}
        source[path.name] = {"opponent": registration["opponent"], "segments": results,
                             "panel_registration_sha256": digest(path / "registration.json"),
                             "panel_report_sha256": digest(path / "report.json")}
    save(args.output, {"scope": "paired simulated deltas, training pools only",
         "weighting": "uniform over pools; uniform over eligible alternatives within each pool",
         "sources": source, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args())
