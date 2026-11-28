"""Confirm a native Preview proposal with independent Showdown continuations."""

from collections import Counter
from statistics import fmean
from time import perf_counter

from ..planning_preview import publish_sets
from ..preview85 import independent_draws
from ..sim import SEATS


# Use the same styles for every rival. Both lineups in a pair use the same
# opponent hypothesis, opponent policy and independently drawn starting RNG.
STYLES = ("ace-code", "joint", "pivot", "joint")
REPEATS = 2


class ShowdownConfirmation:
    def __init__(self, reviewer):
        self.reviewer = reviewer
        self.counts = Counter()
        self.result = None

    def clear(self):
        self.counts.clear()
        self.result = None

    def __call__(self, decision, anchor, candidate, hypotheses, deadline):
        board = publish_sets(decision.observation, self.reviewer.cards)
        rosters = {seat: [self.reviewer.cards[mon["species"]] for mon in board[key]]
                   for seat, key in zip(SEATS, ("team", "opponent_team"), strict=True)}
        draws = independent_draws(decision, "native-showdown-confirm-v1", REPEATS * len(hypotheses))
        pairs = []
        self.counts["native_preview_cross_attempted"] += 1
        try:
            for round_index in range(REPEATS):
                for index, reply in enumerate(hypotheses):
                    seed = draws[round_index * len(hypotheses) + index]
                    style = STYLES[(index + round_index) % len(STYLES)]
                    if perf_counter() >= deadline:
                        raise TimeoutError
                    before = self.reviewer._play(rosters, anchor, reply, seed, style, deadline)
                    after = self.reviewer._play(rosters, candidate, reply, seed, style, deadline)
                    pairs.append({"world": index, "style": style, "before": before, "after": after})
        except TimeoutError:
            self.counts["native_preview_cross_budget"] += 1
            self.result = {"pairs": pairs, "accepted": False, "status": "budget"}
            return False
        except (KeyError, RuntimeError, ValueError, OSError):
            self.counts["native_preview_cross_error"] += 1
            self.result = {"pairs": pairs, "accepted": False, "status": "error"}
            return False
        finally:
            self.counts["native_preview_cross_pairs"] += len(pairs)

        margins = [row["after"] - row["before"] for row in pairs]
        accepted = sum(margins) >= 1.
        self.counts["native_preview_cross_veto"] += not accepted
        self.result = {"pairs": pairs, "accepted": accepted, "status": "complete", "gain": fmean(margins)}
        return accepted
