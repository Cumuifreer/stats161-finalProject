"""Audit paired Showdown outcomes, actual openings, clock events and proposal use."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS


OPENING = ("actor", "first", "battle_seed", "roster", "lineups")


def audit(path, control_name, candidate_name, require_identical=False):
    data = read(path / "matches.json")
    control, candidate = (data["records"][arm] for arm in (control_name, candidate_name))
    if control.keys() != candidate.keys() or control.keys() != data["pools"].keys():
        raise ValueError("The arms must cover the same card pools")
    differing = Counter()
    effects = defaultdict(list)
    groups = defaultdict(Counter)
    clocks = defaultdict(Counter)
    proposals, projected = Counter(), Counter()
    for root, rivals in control.items():
        if rivals.keys() != candidate[root].keys():
            raise ValueError(f"Opponent sets differ at pool {root}")
        pooled = []
        for name, games in rivals.items():
            left, right = ({game["actor"]: game for game in batch}
                           for batch in (games, candidate[root][name]))
            if left.keys() != set(SEATS) or left.keys() != right.keys() or len(games) != 2 or len(candidate[root][name]) != 2:
                raise ValueError(f"Missing a valid seat swap at pool {root} for {name}")
            pair = []
            for seat in SEATS:
                a, b = left[seat], right[seat]
                changes = [key for key in OPENING if a[key] != b[key]]
                if require_identical and changes:
                    raise ValueError(f"Matched opening changed at pool {root}, {name}, {seat}: {changes}")
                differing.update(changes)
                status = "different_setup" if changes else "equal_setup"
                before, after = (int(g["winner"] == seat) for g in (a, b))
                group = groups[name]
                group[status] += 1
                group[f"{status}_win_difference"] += after - before
                group[f"baseline_wins_{status}"] += before
                group[f"candidate_wins_{status}"] += after
                pair.append(after - before)
                for arm, game in ((control_name, a), (candidate_name, b)):
                    for totals in game["counts"].values():
                        clocks[arm].update({key: value for key, value in totals.items()
                                            if key.endswith(("_timeout", "_forfeit")) or "illegal" in key})
                proposals.update(b.get("planning", {}))
                projected.update(b.get("typed_proposer", {}))
            effects[name].append(mean(pair))
            pooled.extend(pair)
        effects["all_rivals"].append(mean(pooled))
    batches = (read(batch) for batch in (path / "batches").glob("*.json"))
    return {"matched_keys": OPENING, "mismatch_counts": dict(differing),
            "results_by_rival": dict(groups),
            "paired_gain": {name: {"difference": mean(scores), "ci95": mean_ci(scores)}
                            for name, scores in effects.items()},
            "search_metrics": dict(proposals), "model_metrics": dict(projected),
            "clock_events": dict(clocks), "wall_seconds": data["wall_seconds"],
            "python_worker_cpu_seconds": sum(batch["python_cpu"] for batch in batches)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--control", default="frozen")
    parser.add_argument("--candidate", default="typed-proposal")
    parser.add_argument("--require-identical", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, audit(args.study, args.control, args.candidate, args.require_identical))
