"""Audit matched Showdown outcomes and actual lineup changes for Preview search."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..game import PREVIEW, ident
from ..sim import SEATS


def forecast_coverage(forecast, actual):
    """Measure the public forecast against the opponent submission after play."""
    def key(action):
        return frozenset(map(ident, action["bring"])), tuple(map(ident, action["leads"]))

    predicted = [key(action) for action, _ in forecast]
    top = {}
    for bring, leads in predicted:
        top.setdefault(bring, leads)
        if len(top) == 4:
            break
    wanted, leads = key(actual)
    return {"forecast_cases": 1, "forecast_top4_bring_hits": int(wanted in top),
            "forecast_top4_ordered_hits": int(top.get(wanted) == leads),
            "forecast_any_bring_hits": int(any(wanted == bring for bring, _ in predicted)),
            "forecast_any_ordered_hits": int((wanted, leads) in predicted)}


def report(run, candidate_arm="native-preview"):
    registration = read(run / "registration.json")
    normal = run / "matches.json"
    result = read(normal if normal.is_file() else run / "audited-development.json")
    if registration["pools"] != result["pools"]:
        raise ValueError("Mismatched pool registration")
    control, candidate = (result["records"][name] for name in ("frozen", candidate_arm))
    if control.keys() != candidate.keys() or control.keys() != result["pools"].keys():
        raise ValueError("A Preview arm did not play every pool")
    counts = defaultdict(Counter)
    effects, elapsed = defaultdict(list), defaultdict(list)
    selected = defaultdict(list)
    for root in sorted(control):
        if control[root].keys() != candidate[root].keys():
            raise ValueError("Opponents must be paired within each pool")
        pool = []
        for rival, games in control[root].items():
            seats = [{game["actor"]: game for game in rows}
                     for rows in (games, candidate[root][rival])]
            if not all(rows.keys() == set(SEATS) for rows in seats):
                raise ValueError("Both sides must play the exact seat swap")
            deltas = []
            for seat in SEATS:
                before, after = (arm[seat] for arm in seats)
                foe = next(s for s in SEATS if s != seat)
                if (any(before[key] != after[key] for key in ("first", "roster", "battle_seed"))
                        or before["lineups"][foe] != after["lineups"][foe]):
                    raise ValueError("Draft, opponent Preview, seat or actual battle seed changed")
                intervention = after.get("native_preview", {})
                original, revised = (game["lineups"][seat] for game in (before, after))
                changed = original != revised
                if changed != bool(intervention.get("native_preview_selected")):
                    raise ValueError("Observed lineup difference disagrees with search telemetry")
                coverage = (forecast_coverage(before["public_preview_forecast"], before["lineups"][foe])
                            if "public_preview_forecast" in before else {})
                estimate = after.get("preview_selection")
                if "preview_selection" in after and changed != (estimate is not None):
                    raise ValueError("A selected lineup lacks its matched forecast evidence")
                cross = after.get("preview_cross_check")
                if bool(cross) != bool(intervention.get("native_preview_cross_attempted")):
                    raise ValueError("The Showdown confirmation attempt lacks its evidence")
                if cross and (cross["accepted"] != changed
                              or len(cross["pairs"]) != intervention.get("native_preview_cross_pairs", 0)):
                    raise ValueError("The Showdown confirmation trace does not match the action")
                key = "changed" if changed else "equal"
                old_win, new_win = (int(game["winner"] == seat) for game in (before, after))
                deltas.append(new_win - old_win)
                additional = after["clocks"][seat][PREVIEW][0] - before["clocks"][seat][PREVIEW][0]
                for label in (rival, "all"):
                    row = counts[label]
                    row.update(intervention)
                    row.update(coverage)
                    if estimate:
                        selected[label].append(estimate["confirm_gain"])
                        row["selected_covered_squads"] += coverage.get("forecast_top4_bring_hits", 0)
                    row[f"{key}_lineup_games"] += 1
                    row[f"{key}_lineup_control_wins"] += old_win
                    row[f"{key}_lineup_candidate_wins"] += new_win
                    row[f"{key}_lineup_outcome_difference"] += before["winner"] != after["winner"]
                    for prefix, game in (("control", before), ("candidate", after)):
                        for events in game["counts"].values():
                            row[f"{prefix}_clock_or_illegal"] += sum(value for name, value in events.items() if
                                name.endswith(("_timeout", "_forfeit")) or "illegal" in name)
                    elapsed[label].append(additional)
            effects[rival].append(mean(deltas))
            pool.extend(deltas)
        effects["all"].append(mean(pool))
    return {name: dict(row) | {"added_preview_p95_ms": float(np.quantile(elapsed[name], .95)),
            "gain": mean(effects[name]), "paired_ci95": mean_ci(effects[name]),
            "selected_mean_simulated_gain": mean(selected[name]) if selected[name] else None}
            for name, row in counts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-arm", default="native-preview",
                        choices=("native-preview", "native-preview-cross", "native-preview-six-worlds"))
    args = parser.parse_args()
    save(args.output, {path.name: report(path, args.candidate_arm) for path in args.run})
