"""Measure what the frozen Draft and Preview search contribute in complete matches."""

from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from .. import lab85
from ..research_ai85 import study


ARMS = dict.fromkeys(("frozen", "baseline-draft", "anchor-preview"), (False, False, False))
BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot


def evaluate(root, cards, rival, args, arm, spec):
    play = lab85.play

    def observed(experiment, catalog, seed, seat, enemy, foe, indexed, candidate):
        with ExitStack() as stack:
            if arm == "baseline-draft":
                # The historical champion picker remains on the same experiment
                # and catalog. Existing battle and preview policies see the new roster.
                stack.enter_context(patch.object(candidate, "draft", None))
            elif arm == "anchor-preview":
                preview = candidate.preview
                call = preview.worker.call

                def anchor_only(command, **kwargs):
                    if command == "compare":
                        preview.counts["ablated_showdown_preview"] += 1
                        return {"calls": 0, "terminals": 0, "timedOut": False, "index": 0}
                    return call(command, **kwargs)

                # Generate the same public opponent Forecast for Battle; bypass
                # the two Preview simulation stages and submit the anchor lineup.
                stack.enter_context(patch.object(preview.worker, "call", anchor_only))
                stack.enter_context(patch.object(preview, "reviewer", None))
            return play(experiment, catalog, seed, seat, enemy, foe, indexed, candidate)

    with patch.object(lab85, "play", observed):
        return BASE_EVALUATE(root, cards, rival, args, "frozen", spec)


def snapshot(args, cards, spec):
    if not (spec["preview"] and spec["full_preview"] and spec["research80"]["draft_bundles"]):
        raise ValueError("This ablation requires the frozen Draft and Preview search")
    return BASE_SNAPSHOT(args, cards, spec) | {"setup_ablation_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    with (
        patch.object(study, "ARMS", ARMS),
        patch.object(study, "evaluate_arm", evaluate),
        patch.object(study, "snapshot", snapshot),
    ):
        study.main()
