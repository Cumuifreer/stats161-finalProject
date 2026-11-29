"""Calibrate the CPU distribution model in the frozen legal-finalist review hook."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .. import lab85
from ..draft_league import pools_for, read
from ..sim import fingerprint
from . import battle_action_effect_review, reply_guard_fixed_setup
from .live_finalist_prior_matches import full_trace
from .paired_terminal_distribution import SUPPORT
from .paired_terminal_distribution_transfer import load_weights
from .terminal_gate_audit import digest


ACTIVE = "distribution-mean"
SHADOW = "distribution-mean-shadow"
base_evaluate = reply_guard_fixed_setup.evaluate
base_lock = reply_guard_fixed_setup.lock


class DistributionReview:
    threshold = .04

    def __init__(self, checkpoint, allowed, *, act):
        torch.set_num_threads(1)
        self.model = load_weights(checkpoint, allowed.tolist(), "cpu").eval()
        self.act = act
        self.support = torch.tensor(SUPPORT, dtype=torch.float32)

    @torch.inference_mode()
    def __call__(self, obs, indices, scores, seat, labels):
        values = torch.as_tensor(obs, dtype=torch.float32)[None]
        actions = torch.as_tensor(indices, dtype=torch.long)[None]
        margins = torch.as_tensor(np.stack((scores.mean(0), scores.min(0)), axis=-1), dtype=torch.float32)[None]
        probabilities = self.model.compare(values, actions, margins)[0].softmax(-1)
        score = (probabilities @ self.support).cpu().numpy()
        return np.pad(score, (1, 0))


def evaluate(root, cards, rival, args, spec):
    with (
        patch.object(lab85, "play", full_trace(lab85.play)),
        patch.object(battle_action_effect_review, "EffectReview", DistributionReview),
        patch.multiple(reply_guard_fixed_setup, EFFECT_ARM=ACTIVE, FINALIST_RESERVE_ARM=SHADOW),
    ):
        return base_evaluate(root, cards, rival, args, spec)


def lock(args, cards, spec):
    plan = read(args.design)
    model = Path(plan["checkpoint"])
    roots = range(args.seed, args.seed + args.pairs)
    pools = pools_for(cards, roots)
    if (args.arms != plan["arms"] or args.opponents != plan["opponents"] or digest(model) != plan["checkpoint_sha256"]
            or fingerprint(list(pools.values())) != plan["planned_pool_order_sha256"]
            or DistributionReview.threshold != plan["threshold"]):
        raise ValueError("The distribution review does not match its prior registration")
    paths = (args.design, Path(__file__), model, model.parent / "config.json",
             Path(__file__).with_name("paired_terminal_distribution.py"),
             Path(__file__).with_name("paired_terminal_distribution_transfer.py"))
    return base_lock(args, cards, spec) | {"distribution_review": {
        "inputs": {str(path): digest(path) for path in paths}, "score": "mean paired gain", "threshold": .04,
        "shadow_keeps_frozen_move": True, "maximum_reserved_seconds": .08}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "ace-trainer", "quicksilver", "source", "runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prior-workspace", action="append", type=Path, default=[])
    args = parser.parse_args()
    plan = read(args.design)
    if plan["opponents"] != ["pivot-pressure"] or plan["pairs"] != 1 or plan["api_attempts"]:
        parser.error("This entry runs the pre-registered single-pool offline calibration")
    for name in ("seed", "pairs", "workers", "opponents"):
        setattr(args, name, plan[name])
    args.finalist_effect = Path(plan["checkpoint"])
    args.teacher = Path("checkpoints/research-learn80/preview-outcome-v1")
    args.preview_reserves = args.native_preview = args.opening_world_screen = False
    args.native_preview_cross_check = args.native_preview_six_worlds = False
    args.checkpoint = args.opponent_checkpoint = args.position_model = None
    with patch.multiple(reply_guard_fixed_setup, evaluate=evaluate, lock=lock,
                       EFFECT_ARM=ACTIVE, FINALIST_RESERVE_ARM=SHADOW):
        reply_guard_fixed_setup.run(args)


if __name__ == "__main__":
    main()
