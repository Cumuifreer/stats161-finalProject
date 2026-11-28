"""Compare finalist ranking stability across two independently seeded public redraws."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..search import _key
from ..sim import fingerprint
from .battle_finalist_matrix import BRIDGE, MatrixWorker
from .live_finalist_fit import fold
from .live_finalist_stability import confirmed, eligible, nomination, terminal_gaps, trials
from .terminal_gate_audit import digest


MODES = ("one_stage", "confirmed")


def other_draws(pair, worlds):
    draws = []
    for draw in pair:
        world = worlds[draw["world"]]
        setup = world["setup"]
        rng = Random(fingerprint(["terminal-replica-v56", setup["seat"], setup["events"],
                                  setup["lineups"], draw["world"], draw["style"], draw["hp"]]))
        seed = [rng.randrange(65536) for _ in range(4)]
        reply = rng.choices(world["replies"], world["mass"], k=1)[0]
        draws.append(draw | {"seed": seed, "reply": reply})
    return draws


def study(frame, worker, counts):
    options = eligible(frame)
    if len(options) < 2:
        return None
    worlds = frame["worlds"]
    first, second = trials(worlds)
    alternate_first, alternate_second = (other_draws(batch, worlds) for batch in (first, second))
    draws = first + second + alternate_first + alternate_second
    request = worker.call("action-effect", setups=[world["setup"] for world in worlds],
                          options=options, trials=draws, budget_ms=25000)
    if reason := request.get("reason"):
        counts["paired_redraw_" + reason] += 1
        return None
    all_gaps = terminal_gaps(request["outcomes"], len(draws), len(options))
    first_a, second_a, first_b, second_b = np.split(all_gaps, 4)
    counts["offline_scored_paths"] += len(draws) * len(options)
    counts["scored_menus"] += 1
    rows = []
    for opened, checked in ((first_a, second_a), (first_b, second_b)):
        old = nomination(np.concatenate((opened, checked)))
        proposed = nomination(opened)
        stable = proposed if proposed and confirmed(opened[:, proposed-1], checked[:, proposed-1]) else 0
        rows.append({"one_stage": old, "confirmed": stable, "first_candidate": proposed,
                     "base_budget": 2 * len(opened) * len(options),
                     "confirmed_budget": len(opened) * len(options) + (2 * len(checked) if proposed else 0)})
    return {"round": frame["round"], "turn": frame["turn"], "options": options, "replicas": rows}


def process(tasks, cards):
    rows, counts = {}, Counter()
    with MatrixWorker() as worker:
        worker.call("configure", cards=cards)
        for root, path, sha in tasks:
            if digest(path) != sha:
                raise ValueError("A replay input changed")
            rows[root] = {game["actor"]: [sample for frame in game["finalists"]
                          if (sample := study(frame, worker, counts)) is not None] for game in read(path)["games"]}
    return rows, counts


def impacts(choices, labels):
    estimates, counts = {mode: [[], []] for mode in MODES}, {mode: Counter() for mode in MODES}
    families = {mode: {} for mode in MODES}
    for item in labels:
        root, family = item["root"], item["cohort"]
        pair = [choices[root][seat] for seat in (game["actor"] for game in item["games"])]
        for mode in MODES:
            pool_gains = [[], []]
            for game, menus in zip(item["games"], pair, strict=True):
                sites = []
                for i in (0, 1):
                    approved = next(((row, row["replicas"][i][mode]) for row in menus if row["replicas"][i][mode]), None)
                    if approved is None:
                        sites.append(None)
                        pool_gains[i].append(0.)
                        continue
                    counts[mode][f"changed_replica_{i}"] += 1
                    row, index = approved
                    sites.append((row["round"], _key(row["options"][index])))
                    scored = next((frame for frame in game["rows"] if frame["round"] == row["round"]), None)
                    if scored is None:
                        counts[mode][f"unmapped_replica_{i}"] += 1
                        pool_gains[i].append(0.)
                    else:
                        option = next(j for j, action in enumerate(scored["options"][1:]) if _key(action) == sites[-1][1])
                        pool_gains[i].append(float(scored["targets"][option].mean()))
                if any(site is not None for site in sites):
                    counts[mode]["union_changes"] += 1
                    counts[mode]["same_site_and_action"] += sites[0] == sites[1]
            means = [fmean(v) for v in pool_gains]
            for i, mean in enumerate(means):
                estimates[mode][i].append(mean)
            families[mode].setdefault(family, []).append(fmean(means))
    return {mode: {"counts": dict(counts[mode]), "effects": [{"gain": fmean(sample), "ci95": mean_ci(sample)}
                             for sample in estimates[mode]],
                   "average_by_family": {rival: fmean(values) for rival, values in families[mode].items()}}
            for mode in MODES}


def run(args):
    if args.output.exists() or args.workers < 1:
        raise ValueError("Use a new replay output directory and positive worker count")
    start = perf_counter()
    plan = read(args.design)
    if plan["source_design_sha256"] != digest(args.source_design):
        raise ValueError("The label design differs from the replication plan")
    jobs = []
    inputs = {str(p): digest(p) for p in (args.design, args.source_design, Path(__file__), BRIDGE,
              Path(__file__).with_name("live_finalist_stability.py"))}
    for group in read(args.source_design)["cohorts"]:
        if group["fold"] != "held":
            continue
        folder = args.source_design.parent / f"live-finalist-capture-{group['key']}"
        completed = folder / "completed.json"
        inputs[str(completed)] = digest(completed)
        for root, item in read(completed)["files"].items():
            jobs.append((root, folder / "pairs" / item["file"], item["sha256"]))
    samples, counts = {}, Counter()
    for part, tally in parallel(process, jobs, args.workers, read(CATALOG)):
        samples.update(part)
        counts.update(tally)
    selection = args.output / "choices.json"
    save(selection, {"counts": dict(counts), "inputs": inputs, "games": samples,
                     "wall_seconds": perf_counter() - start})
    checksum = digest(selection)
    labels, pools, evidence, _ = fold(args.labels, args.source_design, "held")
    if samples.keys() != pools.keys():
        raise ValueError("The selection and label pool partitions differ")
    outcomes = impacts(samples, labels)
    comparison = [row for pair in samples.values() for game in pair.values() for row in game]
    budgets = {k: sum(declared[k] for row in comparison for declared in row["replicas"])
               for k in ("base_budget", "confirmed_budget")}
    if budgets["confirmed_budget"] > budgets["base_budget"] or digest(selection) != checksum:
        raise RuntimeError("A comparison exceeded the original cost or modified its choices")
    save(args.output / "report.json", {"selection_sha256": checksum, "labels": evidence,
         "pools": len(pools), "games": len(pools) * 2, "outcomes": outcomes, "budget_for_each_mode": budgets,
         "scope": "old development menus, selection independent of the simulated assessment draws", "api_attempts": 0})
    print(outcomes, budgets, dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "source-design", "labels", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", required=True, type=int)
    run(parser.parse_args())
