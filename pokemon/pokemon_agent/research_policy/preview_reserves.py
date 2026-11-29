"""Compare reserve pairs while retaining the selected ordered Preview leads."""

from collections import Counter
from time import perf_counter

from ..combination_preview import signature
from ..planning_preview import publish_sets
from ..preview85 import independent_draws
from ..sim import SEATS


STYLES = ("ace-code", "pivot", "joint")


class ReserveReview:
    def __init__(self, reviewer):
        self.original = reviewer
        self.counts = Counter()

    def __call__(self, decision, anchor, forecast, deadline):
        worlds = {}
        for reply, _ in forecast:
            worlds.setdefault(signature(reply)[0], reply)
        replies = list(worlds.values())[:4]
        if len(replies) < 3 or perf_counter() + 1 >= deadline:
            return anchor
        alternatives = {}
        for action in decision.actions:
            if action["leads"] == anchor["leads"]:
                alternatives.setdefault(signature(action)[0], action)
        alternatives.pop(signature(anchor)[0], None)
        actions = [anchor, *alternatives.values()]
        if len(actions) < 2:
            return anchor

        cutoff = min(deadline, perf_counter() + 10.)
        board = publish_sets(decision.observation, self.original.cards)
        rosters = {seat: [self.original.cards[mon["species"]] for mon in board[side]]
                   for seat, side in zip(SEATS, ("team", "opponent_team"), strict=True)}
        draws = iter(independent_draws(decision, "preview-reserves-v1", 3 * len(replies)))

        def measure(ours, theirs, seed, style):
            outcome = self.original._play(rosters, ours, theirs, seed, style, cutoff)
            self.counts["reserve_rollouts"] += 1
            return outcome

        try:
            scores = [0.] * len(actions)
            for i, reply in enumerate(replies):
                seed = next(draws)
                style = STYLES[i % len(STYLES)]
                scores = [score + measure(action, reply, seed, style)
                          for score, action in zip(scores, actions, strict=True)]
            candidate = max(range(len(actions)), key=scores.__getitem__)
            self.counts["reserve_screened"] += 1
            self.counts["reserve_pairs_considered"] += len(actions)
            if scores[candidate] - scores[0] < 1.:
                return anchor

            by_world = []
            for i, reply in enumerate(replies):
                margin = 0.
                for offset in (1, 2):
                    seed = next(draws)
                    style = STYLES[(i + offset) % len(STYLES)]
                    margin += measure(actions[candidate], reply, seed, style) - measure(anchor, reply, seed, style)
                by_world.append(margin)
            self.counts["reserve_confirmed"] += 1
        except TimeoutError:
            self.counts["reserve_budget"] += 1
            return anchor
        except (RuntimeError, ValueError, OSError):
            self.counts["reserve_error"] += 1
            return anchor

        if sum(by_world) < 2. or sum(max(0., -margin) for margin in by_world) > 1.:
            return anchor
        self.counts["reserve_changes"] += 1
        return decision.validate(actions[candidate])
