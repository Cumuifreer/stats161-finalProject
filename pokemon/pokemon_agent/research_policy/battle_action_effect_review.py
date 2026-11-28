"""Apply the same value model to a validated finalist menu in both benchmark arms."""

import numpy as np
import torch

from .battle_action_effect_train import THRESHOLD, load
from .pikapro_entities import INPUTS, SLOT_CHOICES


class EffectReview:
    threshold = THRESHOLD

    def __init__(self, checkpoint, allowed, *, act):
        self.model, config = load(checkpoint, "cpu")
        if config["action_indices"] != allowed.tolist() or config["threshold"] != self.threshold:
            raise ValueError("The paired effect model and live action space or threshold differ")
        self.model.eval()
        self.act = act
        with torch.inference_mode():
            self.model(torch.zeros((1, INPUTS)), torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 1, 2)))

    @torch.inference_mode()
    def __call__(self, obs, indices, scores, seat, labels):
        if not all(0 <= j < SLOT_CHOICES**2 for j in indices):
            raise ValueError("Only joint Battle actions are supported")
        margins = np.stack((scores.mean(0), scores.min(0)), axis=-1)
        values, _ = self.model(torch.as_tensor(obs, dtype=torch.float32)[None], torch.tensor(indices)[None],
                               torch.as_tensor(margins, dtype=torch.float32)[None])
        return values[0].sigmoid().numpy()
