"""Verify the fixed Draft and ordered leads in a reserve-only comparison."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from ..combination_preview import signature
from ..draft_league import read, save
from ..game import PREVIEW
from ..sim import SEATS
from .matched_opening_audit import audit


def report(path):
    data = read(path / "matches.json")
    result = audit(path, "frozen", "preview-reserves")
    result["reserve_only"] = {}
    counts = defaultdict(Counter)
    added = defaultdict(list)
    for root, control in data["records"]["frozen"].items():
        for rival, pair in control.items():
            other = {game["actor"]: game for game in data["records"]["preview-reserves"][root][rival]}
            for before in pair:
                seat = before["actor"]
                foe = next(player for player in SEATS if player != seat)
                after = other[seat]
                if any(before[key] != after[key] for key in ("roster", "first", "battle_seed")):
                    raise ValueError(f"Unexpected Draft or seed difference at {root}/{rival}/{seat}")
                original, candidate = before["lineups"][seat], after["lineups"][seat]
                changed = signature(original)[0] != signature(candidate)[0]
                stats = after.get("reserves", {})
                if (before["lineups"][foe] != after["lineups"][foe] or original["leads"] != candidate["leads"]
                        or (not changed and original != candidate) or changed != bool(stats.get("reserve_changes"))):
                    raise ValueError(f"Unregistered Preview difference at {root}/{rival}/{seat}")
                a, b = (game["clocks"][seat][PREVIEW][0] for game in (before, after))
                for name in (rival, "all_rivals"):
                    counts[name].update(stats)
                    counts[name]["paired_games"] += 1
                    if not changed and before["winner"] != after["winner"]:
                        counts[name]["equal_lineup_different_winner"] += 1
                    added[name].append(b - a)
    for name, times in added.items():
        times.sort()
        result["reserve_only"][name] = dict(counts[name]) | {
            "mean_added_preview_ms": mean(times), "added_preview_p95_ms": times[min(len(times) - 1, int(.95 * len(times)))],
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, report(args.study))
