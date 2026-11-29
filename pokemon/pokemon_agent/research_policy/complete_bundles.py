"""Review the second pick of an unchanged, consecutive Draft pair."""

from random import Random
from statistics import mean
from time import perf_counter

import torch

from ..draft_bundles import DraftBundles
from ..draft_forecast import public_draft
from ..draft_value import DraftRollout
from ..game import DRAFT, DECISION_LIMIT
from ..sim import fingerprint


class CompleteBundles(DraftBundles):
    def __init__(self, experiment, **settings):
        super().__init__(experiment, **settings)
        self.pending = None
        self.verifier = DraftRollout(experiment.league.simulator, experiment.original_cards, experiment.profiles)

    @torch.inference_mode()
    def __call__(self, decision):
        started = perf_counter()
        old_review_count = self.counts["reviewed"]
        pending, self.pending = self.pending, None
        anchor = super().__call__(decision)
        pick = decision.observation["pick"]
        if self.counts["reviewed"] > old_review_count and self.second is None:
            self.pending = pick + 1, anchor["card_id"]
        own = decision.observation["picked"]
        if not own or pending != (pick, own[-1]["card_id"]) or len(decision.actions) < 2:
            return anchor
        return self.confirm_second(decision, anchor, started)

    def confirm_second(self, decision, anchor, started):
        seconds = decision.seconds_left if decision.seconds_left is not None else DECISION_LIMIT[DRAFT]
        deadline = started + seconds - .45
        if perf_counter() + .25 >= deadline:
            return anchor
        _, own, foe, available, pick, order = public_draft(decision, self.prior.index)
        if pick < 3 or order[pick - 2:pick] != [0, 0]:
            return anchor
        options = [anchor, *(a for a in decision.actions if a != anchor)]
        rng = Random(fingerprint(["draft-pair-followup", pick, sorted(own), sorted(foe), sorted(available)]))
        noises = [[[0.] * len(self.prior.items) for _ in range(2)]]
        noises.extend([[list(rng.gauss(0, scale) for _ in self.prior.items)
                         for scale in (.14, .28 + .05 * (i % 3))] for i in range(11)])
        completions = [[self.prior._finish(available, (own, foe), self.prior.index[action["card_id"]], order,
                                         pick, noise, i + 1) for i, noise in enumerate(noises)]
                       for action in options]
        if not all(completions[0]):
            self.counts["followup_incomplete_anchor"] += 1
            return anchor
        valid = [i for i, team in enumerate(completions) if all(team)]
        if len(valid) < 2:
            return anchor
        batch = torch.tensor([team for i in valid for team in completions[i]])
        scores = self.model(batch).sigmoid().view(len(valid), len(noises)).tolist()
        means = [mean(values) for values in scores]
        best = max(range(len(valid)), key=means.__getitem__)
        differences = [new - old for old, new in zip(scores[0], scores[best], strict=True)]
        self.counts["followup_scored"] += 1
        self.counts["followup_evaluated"] += len(valid)
        if mean(differences) < self.margin or sum(value > 0 for value in differences) < 8:
            return anchor
        left = deadline - perf_counter()
        if left < .5:
            self.counts["followup_clock_skip"] += 1
            return anchor
        before = self.verifier.activity.copy()
        accepted = self.verifier.compare(completions[0], completions[valid[best]], rng, left)
        for field in ("rollout_games", "rollout_fallbacks"):
            self.counts["followup_" + field] += self.verifier.activity[field] - before[field]
        self.counts["followup_reviewed"] += 1
        self.counts["followup_changed"] += accepted
        return options[valid[best]] if accepted else anchor
