"""Policy and value over the 12 player-visible Pokémon rows and the field."""

from math import sqrt

import torch
from torch import nn


MONS = 12
ROW = 136
FIELD = 56
INPUTS = MONS * ROW + FIELD
SLOT_CHOICES = 27
PAIR_RANK = 12
PREVIEW_CHOICES = 360
ENTITY_MODELS = ("entity", "entity-factored")


class EntityPolicy(nn.Module):
    action_context = None

    def __init__(self, inputs, actions, width, blocks):
        super().__init__()
        if inputs != INPUTS:
            raise ValueError("Expected the attested Pikapro basic observation layout")
        self.mon = nn.Linear(ROW, width)
        self.field = nn.Linear(FIELD, width)
        self.position = nn.Parameter(torch.randn(MONS + 1, width) * .03)
        layer = nn.TransformerEncoderLayer(width, 8, dim_feedforward=2*width, batch_first=True, norm_first=True,
                                           activation="gelu", dropout=0.)
        self.layers = nn.TransformerEncoder(layer, blocks, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.policy = nn.Linear(width, actions)
        self.value = nn.Linear(width, 1)
        with torch.no_grad():
            self.policy.weight.mul_(.04)
            self.policy.bias.zero_()
            self.value.bias.zero_()

    def context(self, observation):
        if observation.shape[-1] != INPUTS:
            raise ValueError("Unexpected course observer layout")
        batch = observation.reshape(-1, INPUTS)
        team = batch[:, :MONS*ROW].reshape(-1, MONS, ROW)
        field = self.field(batch[:, MONS*ROW:]).unsqueeze(1)
        visible_rows = team[..., 0] > 0
        mask = torch.cat((~visible_rows, torch.zeros_like(visible_rows[:, :1])), dim=1)
        features = torch.cat((self.mon(team), field), dim=1) + self.position
        return self.layers(features, src_key_padding_mask=mask)[:, -1]

    def forward(self, observation):
        combined = self.context(observation)
        shape = observation.shape[:-1]
        return self.policy(combined).reshape(*shape, -1), self.value(combined).reshape(shape)


class FactorizedEntityPolicy(EntityPolicy):
    """Score the two slots and a learned compatibility between their choices."""

    def __init__(self, inputs, actions, width, blocks):
        if actions != SLOT_CHOICES ** 2 + PREVIEW_CHOICES:
            raise ValueError("Expected the course joint order followed by all team-preview actions")
        super().__init__(inputs, actions, width, blocks)
        dense = self.policy
        self.policy = nn.Linear(width, PREVIEW_CHOICES)
        self.marginals = nn.Linear(width, 2 * SLOT_CHOICES)
        self.compatibility = nn.Linear(width, 2 * SLOT_CHOICES * PAIR_RANK)
        with torch.no_grad():
            self.policy.weight.copy_(dense.weight[-PREVIEW_CHOICES:])
            self.policy.bias.copy_(dense.bias[-PREVIEW_CHOICES:])
            self.marginals.weight.mul_(.04)
            self.marginals.bias.zero_()
            self.compatibility.weight.mul_(.30)
            self.compatibility.bias.zero_()

    def forward(self, observation):
        context = self.context(observation)
        left, right = self.marginals(context).reshape(-1, 2, SLOT_CHOICES).unbind(1)
        factors_a, factors_b = self.compatibility(context).reshape(-1, 2, SLOT_CHOICES, PAIR_RANK).unbind(1)
        affinity = torch.bmm(factors_a, factors_b.transpose(1, 2)) / sqrt(PAIR_RANK)
        joint = left.unsqueeze(-1) + right.unsqueeze(-2) + affinity
        logits = torch.cat((joint.flatten(1), self.policy(context)), dim=1)
        shape = observation.shape[:-1]
        return logits.reshape(*shape, -1), self.value(context).reshape(shape)


def entity_model(name):
    return {"entity": EntityPolicy, "entity-factored": FactorizedEntityPolicy}[name]
