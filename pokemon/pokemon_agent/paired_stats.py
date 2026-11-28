"""Conservative binomial bounds for seat-swapped matches."""

from math import comb


def exact_lower(successes, count, alpha):
    if not successes:
        return 0.
    coefficients = [(i, comb(count, i)) for i in range(successes, count + 1)]
    low, high = 0., 1.
    for _ in range(48):
        midpoint = (low + high) / 2
        tail = sum(c * midpoint**i * (1 - midpoint)**(count - i) for i, c in coefficients)
        if tail < alpha:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2


def exact_cluster_interval(wins):
    # Winning both seats is a lower bound on the per-pool win rate.
    # Winning either seat is an upper bound on that same rate.
    return [exact_lower(wins.count(2), len(wins), .025), 1 - exact_lower(wins.count(0), len(wins), .025)]
