"""Test whether early material-deficit penalties improve simulated terminal choices."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from ..draft_last_pick import mean_ci
from ..draft_league import save
from ..planning_refine import robust_scores
from .public_leaf_fit import load_cases, targets
from .terminal_gate_audit import digest


WEIGHTS = (.15, .35, .55, .80)


def branches(case, counts):
    result = []
    for option in case["matrix"]:
        row = []
        for cell in option:
            if cell is None:
                break
            leaves = []
            for leaf in cell:
                goal = targets(leaf, counts)
                if goal is None:
                    break
                if "features" in leaf:
                    own, foe = leaf["features"]
                    if not 0 <= own[0] <= 4 or not 0 <= foe[0] <= 4:
                        raise ValueError("Unexpected live-mon count in recorded view")
                    deficit = max(0, foe[0] - own[0])
                else:
                    deficit = 0
                leaves.append((leaf["score"], goal, deficit))
            if not leaves or len(leaves) != len(cell):
                break
            row.append(tuple(.38 * first + .62 * second for first, second in zip(leaves[0], leaves[-1], strict=True)))
        if len(row) == len(case["weights"]):
            result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh diagnostic path")
    files = [Path(__file__), args.data / "registration.json", args.data / "completed.json"]
    source = {str(path): digest(path) for path in files}
    cases, observed = defaultdict(list), Counter()
    started = perf_counter()
    for case in load_cases(args.data):
        if case["turn"] > 2:
            continue
        options = branches(case, observed)
        if len(options) < 2:
            continue
        priors = [weight / sum(case["weights"]) for weight in case["weights"]]
        original = robust_scores([[[x] for x, _, _ in row] for row in options], priors)
        outcome = robust_scores([[[y] for _, y, _ in row] for row in options], priors)
        reference = max(range(len(options)), key=original.__getitem__)
        for weight in WEIGHTS:
            score = robust_scores([[[x - weight * risk] for x, _, risk in row] for row in options], priors)
            chosen = max(range(len(options)), key=score.__getitem__)
            cases[(case["held"], weight)].append((case["pool"], outcome[chosen] - outcome[reference], chosen != reference))
    report = {}
    for (held, weight), rows in cases.items():
        pools = defaultdict(list)
        for root, difference, _ in rows:
            pools[root].append(difference)
        values = [mean(results) for results in pools.values()]
        split = report.setdefault("held" if held else "training", {})
        split[str(weight)] = {"positions": len(rows), "pools": len(pools), "changed": sum(row[2] for row in rows),
                              "difference": mean(values), "pool_ci95": mean_ci(values)}
    winner = max(WEIGHTS, key=lambda weight: report["training"][str(weight)]["difference"])
    if any(digest(Path(name)) != value for name, value in source.items()):
        raise RuntimeError("A registered input changed")
    save(args.output, {"inputs": source, "report": report, "choice_by_training": winner, "api_cost_usd": 0,
         "stage": "development simulated terminal outcomes", "seconds": perf_counter() - started})
    print(report, flush=True)


if __name__ == "__main__":
    main()
