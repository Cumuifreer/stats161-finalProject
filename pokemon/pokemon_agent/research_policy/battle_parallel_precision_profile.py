"""Measure exact parity and bounded wall time for early parallel continuations."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np

from ..draft_leaf import CATALOG
from ..draft_league import read, save
from .battle_parallel_precision import IPC_SECONDS, ParallelPrecision, independent_trials
from .terminal_gate_audit import digest


def positions(directory, spec):
    files = {}
    rows = []
    for name in spec["panels"]:
        folder = directory / name
        report = folder / "report.json"
        files[str(report)] = digest(report)
        found = []
        for root, sha in sorted(read(report)["samples"].items()):
            path = folder / "samples" / f"{root}.json"
            if digest(path) != sha:
                raise ValueError("A previously registered replay changed")
            early = [row for game in read(path).values() for row in game["frames"] if row["turn"] <= 2]
            if early:
                files[str(path)] = sha
                found.append((name, root, early[0]))
            if len(found) == spec["positions_per_panel"]:
                break
        if len(found) < spec["positions_per_panel"]:
            raise ValueError(f"Not enough independent timing positions in {name}")
        rows.extend(found)
    return files, rows


def quantiles(values):
    return {key: float(np.quantile(values, q)) for key, q in (("p50", .50), ("p95", .95), ("max", 1.))}


def run(args):
    if args.output.exists():
        raise ValueError("Use a fresh timing report")
    design = read(args.design)
    spec = design["replay"]
    locked, rows = positions(args.design.parent, spec)
    locked[str(args.design)] = digest(args.design)
    cards = read(CATALOG)
    cap = spec["maximum_series_seconds"] - IPC_SECONDS
    observed = []
    with ExitStack() as stack:
        serial = stack.enter_context(ParallelPrecision(cards, lanes=1))
        parallel = stack.enter_context(ParallelPrecision(cards, lanes=spec["parallel_lanes"]))
        hard = stack.enter_context(ParallelPrecision(cards, lanes=spec["parallel_lanes"]))
        warm = rows[0][2]
        for executor in (serial, parallel, hard):
            trials = independent_trials(warm["setups"], warm["scenarios"])
            reply = executor.run(warm["setups"], warm["actions"], trials, perf_counter() + 15.)
            if reply["pairs"] != len(trials) or "reason" in reply:
                raise ValueError("Warm-up failed")
        for i, (panel, seed, row) in enumerate(rows):
            trials = independent_trials(row["setups"], row["scenarios"])
            variants = [("serial", serial, 15.), ("parallel", parallel, 15.)]
            if i % 2:
                variants.reverse()
            if hard.disabled:
                hard = stack.enter_context(ParallelPrecision(cards, lanes=spec["parallel_lanes"]))
            variants.append(("capped", hard, cap))
            elapsed, results = {}, {}
            for name, pool, seconds in variants:
                start = perf_counter()
                results[name] = pool.run(row["setups"], row["actions"], trials, start + seconds)
                elapsed[name] = (perf_counter() - start) * 1000
            for name in ("serial", "parallel"):
                if results[name]["pairs"] != len(trials) or "reason" in results[name]:
                    raise ValueError(f"{name} did not complete parity replay")
            expected = results["serial"]["outcomes"]
            capped_reason = results["capped"].get("reason")
            if expected != results["parallel"]["outcomes"] or (
                    not capped_reason and expected != results["capped"]["outcomes"]):
                raise RuntimeError("Parallel execution changed a branch outcome")
            observed.append({"source": panel, "seed": seed, "turn": row["turn"], "paths": len(trials) * len(row["actions"]),
                             "elapsed_ms": elapsed, "capped_reason": capped_reason})
            print(f"Paired parity {i + 1}/{len(rows)}: {elapsed['parallel']:.0f} ms", flush=True)
    if any(digest(Path(path)) != sha for path, sha in locked.items()):
        raise RuntimeError("Replay input changed during timing")
    complete = sum(row["capped_reason"] is None for row in observed)
    summary = {arm: quantiles([row["elapsed_ms"][arm] for row in observed]) for arm in ("serial", "parallel", "capped")}
    save(args.output, {"locked": locked, "scope": "prior development positions, two actions, timed after warm-up",
                       "positions": len(observed), "capped_complete": complete, "quantiles_ms": summary,
                       "qualified": complete / len(observed) >= design["gate"]["warm_replay_min_fraction"],
                       "all_outcomes_identical": True, "decisions": observed, "api_attempts": 0})
    print(summary, complete, len(observed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
