"""Review a frozen early Battle action with a small calibrated score."""

from pathlib import Path

import numpy as np
import torch

from ..draft_league import read
from .battle_action_effect_review import EffectReview
from .battle_precision_data import screen
from .pikapro_entities import SLOT_CHOICES
from .terminal_gate_audit import digest


def stable_targets(draws, margin):
    first, second = draws[:4].mean(0), draws[4:8].mean(0)
    average = (first + second) / 2
    agree = (first * second > 0) & (np.abs(average) >= margin)
    return average, np.where(agree, average, 0.)


def search_features(indices, scores):
    slots = np.asarray(indices)
    changed_first = slots[1:] // SLOT_CHOICES != slots[0] // SLOT_CHOICES
    changed_second = slots[1:] % SLOT_CHOICES != slots[0] % SLOT_CHOICES
    return np.column_stack((scores.mean(0)[1:], scores.min(0)[1:],
                            np.ptp(scores, axis=0)[1:], changed_first, changed_second))


def standardize(features, center, scale):
    return np.clip((features - center) / scale, -8., 8.)


def fit_ridge(features, targets, weights, penalty):
    x, y, w = (torch.as_tensor(value, dtype=torch.float64) for value in (features, targets, weights))
    w = w / w.sum()
    center = w @ x
    scale = (w @ (x - center).square()).sqrt().clamp_min(.05)
    inputs = torch.cat((torch.ones_like(w[:, None]), ((x - center) / scale).clamp(-8., 8.)), dim=1)
    regularizer = torch.full((inputs.shape[1],), penalty, dtype=inputs.dtype)
    regularizer[0] = 0.
    weighted = inputs.T * w
    fitted = torch.linalg.solve(weighted @ inputs + regularizer.diag(), weighted @ y)
    return {"center": center.tolist(), "scale": scale.tolist(), "intercept": float(fitted[0]),
            "coefficients": fitted[1:].tolist()}


def predict(head, features):
    scaled = standardize(features, np.asarray(head["center"]), np.asarray(head["scale"]))
    return (scaled * head["coefficients"]).sum(axis=-1) + head["intercept"]


def with_model(review, obs, indices, scores):
    probabilities = review(obs, indices, scores, None, None)
    gap = probabilities[1:] - probabilities[0]
    return np.column_stack((search_features(indices, scores), gap)), gap


class OpportunityReview:
    def __init__(self, config, allowed, *, act):
        data = read(config)
        checkpoint = Path(data["base_model"])
        if (digest(checkpoint) != data["base_sha256"]
                or digest(checkpoint.parent / "config.json") != data["base_config_sha256"]):
            raise ValueError("The calibrated finalist checkpoint changed")
        self.review = EffectReview(checkpoint, allowed, act=False)
        self.head = data["heads"]["stable_with_model"]
        self.threshold = data["cutoff"]
        self.turns = data["turns"]
        self.act = act

    def accepts(self, turn):
        return turn in self.turns

    @torch.inference_mode()
    def __call__(self, obs, indices, scores, seat, labels):
        choices = screen(scores)
        values = np.full(len(indices), -np.inf)
        values[0] = 0.
        if len(choices) > 1:
            features, _ = with_model(self.review, obs, [indices[j] for j in choices], scores[:, choices])
            values[choices[1:]] = predict(self.head, features)
        return values
