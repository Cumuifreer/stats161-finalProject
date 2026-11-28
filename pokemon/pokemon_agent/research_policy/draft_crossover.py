"""Attribute the historical matchup to Draft while keeping Preview and Battle roles."""

from pathlib import Path
from unittest.mock import patch

from .. import lab85
from ..game import DRAFT
from ..research80.forecast import EnsembleLeadPrior
from ..research_ai85 import study
from .terminal_gate_audit import digest


ARMS = dict.fromkeys(("frozen", "legacy-own-draft", "draft-swapped"), (False, False, False))
BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot


class WithDraft:
    def __init__(self, policy, draft):
        self.policy, self.draft = policy, draft

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def __call__(self, decision):
        if decision.phase != DRAFT:
            return self.policy(decision)
        observer = getattr(self.policy.preview, "lead_prior", None)
        if isinstance(observer, EnsembleLeadPrior):
            observer.observe(decision)
        return self.draft(decision)


def evaluate(root, cards, rival, args, arm, spec):
    if rival != "baseline70":
        raise ValueError("The Draft crossover compares the two historical local policies")
    original = lab85.play

    def play(experiment, catalog, seed, seat, name, peer, indexed, candidate):
        if candidate.draft is None or peer.draft is not None:
            raise ValueError("The crossover requires the two documented Draft policies")
        if arm == "frozen":
            ours, theirs = candidate, peer
        else:
            def legacy(decision):
                return experiment.choose(decision, "champion")

            ours = WithDraft(candidate, legacy)
            theirs = WithDraft(peer, candidate.draft) if arm == "draft-swapped" else peer
        game = original(experiment, catalog, seed, seat, name, theirs, indexed, ours)
        game["draft_role"] = arm
        return game

    with patch.object(lab85, "play", play):
        return BASE_EVALUATE(root, cards, rival, args, "frozen", spec)


def snapshot(args, cards, spec):
    if args.opponents != ["baseline70"] or not spec["research80"]["draft_bundles"]:
        raise ValueError("Use the historical 70% opponent and the frozen DraftBundles candidate")
    return BASE_SNAPSHOT(args, cards, spec) | {
        "draft_crossover": digest(Path(__file__)),
        "scope": "Candidate and rival keep Preview and Battle roles. Only Draft roles change.",
    }


if __name__ == "__main__":
    with (patch.object(study, "ARMS", ARMS), patch.object(study, "evaluate_arm", evaluate),
          patch.object(study, "snapshot", snapshot)):
        study.main()
