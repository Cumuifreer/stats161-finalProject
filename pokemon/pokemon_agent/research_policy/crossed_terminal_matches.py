"""Evaluate the qualified 100M crossed head and the pooled head with matched shadows."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ..draft_league import read
from . import paired_terminal_distribution_qualification as common
from .battle_precision_data import screen
from .crossed_terminal_train import CrossedDistribution, THRESHOLD
from .paired_terminal_distribution import EntityPolicy, SUPPORT
from .terminal_gate_audit import digest


MODELS = ("pooled", "crossed")
ARMS = ["frozen", *(f"{name}-{arm}" for name in MODELS for arm in ("shadow", "active"))]
BASE_EVALUATE = common.evaluate
BASE_LOCK = common.lock
TRAINING = Path("checkpoints/policy-lab/crossed-terminal-v59")


class Review:
    threshold = THRESHOLD

    def __init__(self, checkpoint, allowed, *, act):
        torch.set_num_threads(1)
        config = read(checkpoint.parent / "config.json")
        if config["action_indices"] != allowed.tolist():
            raise ValueError("The trained head expects the registered joint action ordering")
        self.model = CrossedDistribution(EntityPolicy(**config["network"]))
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.model.eval()
        self.support = torch.as_tensor(SUPPORT, dtype=torch.float32)
        self.act = act

    @torch.inference_mode()
    def __call__(self, obs, indices, scores, seat, labels):
        picks = screen(scores)
        values = np.full(len(indices), -np.inf)
        values[0] = 0.
        if len(picks) > 1:
            moves = torch.as_tensor([indices[j] for j in picks], dtype=torch.long)[None]
            margins = np.stack((scores.mean(0), scores.min(0)), axis=-1)[picks]
            state = torch.as_tensor(obs, dtype=torch.float32)[None]
            logits = self.model.compare(state, moves, torch.as_tensor(margins, dtype=torch.float32)[None])
            values[picks[1:]] = (logits.softmax(-1) @ self.support).min(-1).values[0].numpy()
        return values


def evaluate(root, cards, args, spec):
    with patch.multiple(common, MODELS=MODELS, ARMS=ARMS, DistributionReview=Review):
        return BASE_EVALUATE(root, cards, args, spec)


def lock(args, cards, spec, design):
    evaluated = TRAINING / "report.json"
    report = read(evaluated)
    if digest(evaluated) != design["source_report_sha256"] or not report["qualification"]["1328"]["eligible_for_full_matches"]:
        raise ValueError("Only the locked qualifying width and comparison may run")
    for model in MODELS:
        path = TRAINING / f"width-1328-{model}" / "selected.pt"
        if args.models[model] != path or design["models"][model]["sha256"] != report["models"][path.parent.name]["sha256"]:
            raise ValueError("Every head must be the fixed final update")
    with patch.object(common, "MODELS", MODELS):
        locked = BASE_LOCK(args, cards, spec, design)
    inputs = locked["distribution_qualification"]["inputs"]
    for path in (evaluated, Path(__file__), Path(__file__).with_name("crossed_terminal_train.py"),
                 Path(__file__).with_name("battle_precision_data.py")):
        inputs[str(path)] = digest(path)
    return locked


if __name__ == "__main__":
    with patch.multiple(common, MODELS=MODELS, ARMS=ARMS, evaluate=evaluate, lock=lock):
        common.main()
