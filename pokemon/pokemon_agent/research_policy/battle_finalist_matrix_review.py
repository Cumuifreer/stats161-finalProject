"""Score public search finalist scenarios inside the normal Battle clock."""

from pathlib import Path

import numpy as np
import torch

from ..draft_league import read
from ..sim import SEATS
from .battle_finalist_head import HEAD_MARGIN, encode
from .battle_finalist_matrix import CONTROLLERS
from .battle_finalist_matrix_fit import ARMS, Context, TerminalHead, inputs, pad
from .pikapro_entities import EntityPolicy
from .pikapro_league import load_policy
from .terminal_gate_audit import digest


class MatrixReview:
    threshold = HEAD_MARGIN

    def __init__(self, checkpoint, cards, allowed, *, act):
        config = read(checkpoint.parent / "config.json")
        self.act = act
        self.arm = config["arm"]
        self.context = Context(cards)
        source = Path(config["start"])
        if (self.arm not in ARMS or config["context_inputs"] != self.context.width
                or not source.is_file() or digest(source) != config["encoder_sha256"]):
            raise ValueError("The finalist head requires its exact public feature and encoder inputs")
        self.body, model_config = load_policy(source, allowed, "cpu")
        width = config["encoder_width"]
        if (type(self.body) is not EntityPolicy or width != self.body.policy.in_features
                or model_config.get("rosters", "legacy") != "legacy"
                or model_config.get("typing", "legacy") != "legacy"):
            raise ValueError("The finalist head requires its dense public Battle encoder")
        self.head = TerminalHead(2 * width + 4 + self.context.width)
        self.head.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.head.eval()
        self.body.eval()
        with torch.inference_mode():
            self.body.context(torch.zeros((1, model_config["network"]["inputs"])))

    def __call__(self, observation, indices, scores, seat, labels):
        local, condition, weights = [], [], []
        for (setup, replies, odds), search in zip(labels, scores, strict=True):
            top = sorted(range(len(odds)), key=odds.__getitem__, reverse=True)[:3]
            mass = sum(odds[index] for index in top)
            foe = setup["lineups"][1 - SEATS.index(seat)]
            for index in top:
                prob = odds[index] / mass
                for controller in range(len(CONTROLLERS)):
                    local.append(pad(search))
                    condition.append(self.context.features(foe, replies[index], controller, prob))
                    weights.append(prob / len(CONTROLLERS) / len(labels))
        margins = [{"indices": indices, "mean_search": scores.mean(0).tolist(),
                    "worst_search": scores.min(0).tolist()}]
        features = encode(self.body, margins, torch.as_tensor(observation)[None], torch.tensor([pad(indices)]))
        rows = torch.arange(len(weights))
        data = {"owner": torch.zeros_like(rows), "local": torch.as_tensor(np.asarray(local, dtype=np.float32)),
                "condition": torch.as_tensor(np.asarray(condition))}
        predictions = self.head(inputs(features, data, rows, self.arm))
        values = torch.tensor(weights) @ predictions
        return values[:len(indices)].numpy()
