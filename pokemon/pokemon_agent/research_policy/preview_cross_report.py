"""Audit whether a second Preview method improves the native proposal."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS
from .native_preview_report import report as setup_report


def audit(path, comparison="native-preview-cross"):
    result = read(path / "matches.json")
    frozen, native, checked = (result["records"][key] for key in ("frozen", "native-preview", comparison))
    assessments = {name: setup_report(path, name) for name in ("native-preview", comparison)}
    rows, effects, timings = defaultdict(Counter), defaultdict(list), defaultdict(list)
    for pool, opponents in frozen.items():
        pooled = []
        for rival, _ in opponents.items():
            a, b = ({game["actor"]: game for game in record[pool][rival]} for record in (native, checked))
            delta = []
            for seat in SEATS:
                before, after = a[seat], b[seat]
                old = before["lineups"][seat]
                changed = old != after["lineups"][seat]
                score = int(after["winner"] == seat) - int(before["winner"] == seat)
                confirmation = after.get("preview_cross_check")
                proposed = bool(before["preview_selection"])
                outcome = ("matched_action" if not changed else
                           "showdown_veto" if proposed and confirmation and not confirmation["accepted"] else
                           "different_action")
                for name in (rival, "all"):
                    rows[name][outcome] += 1
                    rows[name][f"{outcome}_outcome_changed"] += before["winner"] != after["winner"]
                    rows[name][f"{outcome}_net_wins"] += score
                    timings[name].append(after["clocks"][seat]["team_preview"][0] -
                                         before["clocks"][seat]["team_preview"][0])
                delta.append(score)
            effects[rival].append(fmean(delta))
            pooled.extend(delta)
        effects["all"].append(fmean(pooled))
    return {"report": result["report"], "paired_change": {name: dict(rows[name]) | {
        "gain": fmean(effects[name]), "paired_ci95": mean_ci(effects[name]),
        "preview_difference_p95_ms": float(np.quantile(timings[name], .95)),
    } for name in effects}, "against_frozen": assessments, "wall_seconds": result["wall_seconds"],
           "python_worker_cpu_seconds": sum(read(file)["python_cpu"] for file in (path / "batches").glob("*.json"))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comparison", default="native-preview-cross",
                        choices=("native-preview-cross", "native-preview-six-worlds"))
    args = parser.parse_args()
    save(args.output, {path.name: audit(path, args.comparison) for path in args.run})
