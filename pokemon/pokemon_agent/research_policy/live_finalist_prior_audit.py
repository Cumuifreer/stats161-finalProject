"""Audit full paired matches and clock costs for the public terminal review."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from .battle_finalist_audit import aggregate, judge
from .live_finalist_prior_matches import ACTIVE, ARMS, SHADOW, method
from .terminal_gate_audit import digest


def trace_difference(reference, candidate):
    for before, after in zip(reference["trace"], candidate["trace"]):
        if before == after:
            continue
        fields = ("round", "seat", "turn")
        if any(before[key] != after[key] for key in fields):
            return "request_order"
        return "our_action" if after["seat"] == candidate["actor"] else "rival_action"
    return "identical" if len(reference["trace"]) == len(candidate["trace"]) else "trace_length"


def audit_panel(folder, design, cards, seen):
    spec = design["groups"][folder.name]
    reg_path, match_path = (folder / name for name in ("registration.json", "matches.json"))
    reg, match = read(reg_path), read(match_path)
    expected = pools_for(cards, range(spec["seed"], spec["seed"] + spec["pairs"]))
    runtime = reg["frozen"]["public_terminal"]
    if (match["pools"] != expected or not seen.isdisjoint(expected.values())
            or reg["max_api_attempts"] or runtime["method"] != design["method"]
            or any(digest(Path(path)) != sha for path, sha in runtime["inputs"].items())):
        raise ValueError("A live panel differs from the preregistered pools, runtime or cost")
    seen.update(expected.values())
    summary = judge(folder, design)
    rival, = spec["opponents"]
    data = match["records"]
    diagnostics = Counter()
    for root in expected:
        shadow = {row["actor"]: row for row in data[SHADOW][root][rival]}
        for row in data[ACTIVE][root][rival]:
            seat = row["actor"]
            controls = shadow[seat].get("finalist_metrics", {})
            active = row.get("finalist_metrics", {})
            if (active.get("changed", 0) != active.get("terminal_supported", 0) or active.get("changed", 0) > 1
                    or controls.get("changed", 0) or controls.get("terminal_supported", 0) > 1):
                raise ValueError("The candidate or the shadow exceeded the registered execution scope")
            kind = trace_difference(shadow[seat], row)
            diagnostics[kind] += 1
            if active.get("changed"):
                diagnostics[f"changed_{kind}"] += 1
                diagnostics["changed_net_wins"] += int(row["winner"] == seat) - int(shadow[seat]["winner"] == seat)
    summary["first_trace_difference"] = dict(diagnostics)
    for arm in ARMS[1:]:
        timings = [game["finalist_metrics"].get("terminal_max_review_us", 0) / 1000.
                   for block in data[arm].values() for game in block[rival]]
        model = summary["opponents"][rival]["models"][arm]
        model["maximum_review_ms"] = max(timings)
        model["counts"].pop("terminal_max_review_us", None)
    return summary, {str(path): digest(path) for path in (reg_path, match_path)}


def run(args):
    if args.output.exists():
        raise ValueError("Use a new audit report")
    design = read(args.design)
    if (design["arms"] != ARMS or design["shadow"] != SHADOW or design["method"] != method()
            or design["api_attempts"] or design["acceptance_pools"]):
        raise ValueError("The report requires the registered public terminal ablation")
    cards, seen = read(CATALOG), set()
    groups, sources, references = {}, [], {str(args.design): digest(args.design)}
    for name, spec in design["groups"].items():
        target = args.design.parent / name
        summary, inputs = audit_panel(target, design, cards, seen)
        groups[name] = summary
        references.update(inputs)
        if spec["scope"] != "calibration":
            sources.append(target)
    if any(digest(Path(path)) != sha for path, sha in references.items()):
        raise RuntimeError("Some match data changed during the audit")
    pooled = aggregate(sources, ARMS)
    rows = [groups[path.name]["opponents"][design["groups"][path.name]["opponents"][0]] for path in sources]
    applied = sum(row["models"][ACTIVE]["games_with_model_change"] for row in rows)
    counts = Counter()
    for row in rows:
        counts.update(row["models"][ACTIVE]["counts"])
    compare = pooled[ACTIVE][f"vs_{SHADOW}"]
    smallest = min(row["comparisons"][f"{ACTIVE} vs {SHADOW}"]["gain"] for row in rows)
    increments = [row["models"][ACTIVE]["battle_p95_ms"] - row["models"]["frozen"]["battle_p95_ms"] for row in rows]
    config = design["gate"]
    completion = counts["terminal_complete"] / max(1, counts["terminal_attempts"])
    lower = compare["paired_ci95"][0]
    conditions = {"changed_games": applied >= config["minimum_switched_games"],
                  "pooled_gain": compare["gain"] >= config["minimum_paired_gain"],
                  "both_seat_interval": (not config["positive_lower_95"]) or lower > 0.,
                  "opponent_floor": smallest >= config["each_rival_minimum_gain"],
                  "completion": completion >= config["minimum_completed_fraction"],
                  "clock": max(increments) <= config["maximum_battle_p95_increment_ms"]}
    save(args.output, {"inputs": references, "groups": groups, "main_pooled": pooled,
         "qualification_games": 3 * pooled["frozen"]["games"], "calibration_games": 3 * sum(
             stats["models"]["frozen"]["games"] for name, group in groups.items()
             if design["groups"][name]["scope"] == "calibration" for stats in group["opponents"].values()),
         "registered_pools": len(seen), "main_active_counts": dict(counts),
         "completion_fraction": completion, "maximum_p95_increment_ms": max(increments),
         "mean_cohort_p95_increment_ms": mean(increments), "gate": conditions, "qualified": all(conditions.values()),
         "new_acceptance_pools": 0, "api_attempts": 0})
    print(pooled, completion, applied, conditions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
