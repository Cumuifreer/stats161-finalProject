"""Plan confidence bounds on complete matches using one observation per card pool."""

import argparse
from math import ceil, log
from pathlib import Path

from ..draft_league import read, save


def kl(observed, null):
    terms = [(p, q) for p, q in ((observed, null), (1 - observed, 1 - null)) if p > 0]
    return sum(p * log(p / q) for p, q in terms)


def lower(observed, pools, alpha):
    """Invert the bounded-mean Chernoff KL bound for independent pool scores in [0, 1]."""
    if not 0 <= observed <= 1 or pools <= 0 or not 0 < alpha < 1:
        raise ValueError("Invalid pool count, rate, or coverage")
    cutoff = log(1 / alpha) / pools
    start, stop = 0., observed
    for _ in range(52 if observed else 0):
        middle = (start + stop) / 2
        if kl(observed, middle) > cutoff:
            start = middle
        else:
            stop = middle
    return start


def precision(target, achieved, rivals, alpha=.05):
    # Each full two-sided interval uses alpha/2. Bonferroni does not require
    # independence between rivals that share the same draft pools.
    tail = alpha / (2 * rivals)
    pools = ceil(log(1 / tail) / kl(achieved, target))
    return {"assumed_observed_win_rate": achieved, "rivals": rivals, "tail_alpha": tail,
            "pools_per_rival": pools, "games_per_rival": 2 * pools}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh planning record")
    held = read(args.report)["report"]
    observed = {rival: {"win_rate": row["win_rate"], "pools": row["pairs"],
                       "bounded_interval_95": [lower(row["win_rate"], row["pairs"], .025),
                                               1 - lower(1 - row["win_rate"], row["pairs"], .025)]}
                for rival, row in held.items() if all(key in row for key in ("win_rate", "pairs"))}
    if not observed:
        raise ValueError("The report must contain paired complete-match summaries")
    save(args.output, {"variance_unit": "mean of two seat-swapped outcomes per unique card pool",
         "method": "two-sided Chernoff KL bound for bounded independent pools",
         "target": .85, "observed": observed, "planning_only": [
            precision(.85, achieved, rivals)
            for achieved in (.87, .88, .89, .90, .92) for rivals in (1, 3, 5)]})


if __name__ == "__main__":
    main()
