"""Compare the reviewed Champions Lab heuristic and search on paired course drafts."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

from ..blind85 import used_pools
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from . import champions_lab_opponent, external_controls
from .terminal_gate_audit import digest


def measure(roots, cards, args):
    return {mode: external_controls.evaluate(SimpleNamespace(**(vars(args) | {"opponent": mode})), cards, roots)
            for mode in champions_lab_opponent.NAMES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "quicksilver", "ace-trainer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--controls", nargs="+", choices=("joint", "tactical"), default=["joint", "tactical"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--pairs", required=True, type=int)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or args.pairs < 2 or args.workers < 1 or len(args.controls) != len(set(args.controls)):
        parser.error("Use new output, two or more card pools and distinct controls")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(roots) or any(not used_pools(cards, root).isdisjoint(pools.values())
                                                   for root in (Path("."), *args.prior_workspace)):
        raise ValueError("The comparison requires fresh development pools")

    def snapshot():
        files = (Path(__file__), Path(external_controls.__file__), Path("pokemon_agent/showdown.cjs"), Path("package-lock.json"))
        return {"comparison_inputs": {str(file): digest(file) for file in files},
                "adapters": {mode: champions_lab_opponent.source_lock(args.source, args.runtime, args.quicksilver,
                                                                    args.ace_trainer, mode)
                             for mode in champions_lab_opponent.NAMES}}

    locked = snapshot()
    save(args.output / "registration.json", {"pools": pools, "inputs": locked, "controls": args.controls, "api_attempts": 0})
    records = {mode: {} for mode in champions_lab_opponent.NAMES}
    started = perf_counter()
    for batch in parallel(measure, roots, args.workers, cards, args):
        for mode, result in batch.items():
            if records[mode].keys() & result.keys():
                raise RuntimeError("A worker returned a duplicate pool")
            records[mode].update(result)
        print(f"Completed {len(records[champions_lab_opponent.FAST])}/{len(roots)} paired pools", flush=True)
    if snapshot() != locked or any(arm.keys() != set(roots) for arm in records.values()):
        raise RuntimeError("Inputs changed or some paired outcomes are missing")
    report = {arm: {control: external_controls.summarize([rows[seed][control] for seed in roots])
                    for control in args.controls} for arm, rows in records.items()}
    fast, search = (records[mode] for mode in champions_lab_opponent.NAMES)
    gain = {}
    for control in args.controls:
        before, after = [[mean(g["winner"] == g["actor"] for g in arm[root][control]) for root in roots]
                         for arm in (fast, search)]
        difference = [right - left for left, right in zip(before, after, strict=True)]
        gain[control] = {"difference": mean(difference), "paired_ci95": mean_ci(difference)}
    save(args.output / "matches.json", {"pools": pools, "records": records, "report": report,
         "search_vs_fast": gain, "wall_seconds": perf_counter() - started})
    print(report, gain, flush=True)


if __name__ == "__main__":
    main()
