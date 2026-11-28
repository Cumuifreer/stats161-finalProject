"""Read the reviewed VGC-Bench BC tensor archive without its serialized SB3 metadata."""

import argparse
from hashlib import file_digest
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import torch
from torch import nn

from ..game import BATTLE, ident


BC_SHA256 = "57f5edcab415cf6ccc1b6231923c8b66d3b1b7249b6b2562b97531471e4ca60b"
TOKEN_FIELDS = 578
TEAM_TOKENS = 12
INDEX_OFFSET = 57
ACTIONS_PER_SLOT = 107


class BehaviorCloningActor(nn.Module):
    """Actor tower described by the pinned VGC-Bench MIT policy implementation."""

    def __init__(self):
        super().__init__()
        self.ability_embed = nn.Embedding(322, 32, max_norm=32**.5)
        self.item_embed = nn.Embedding(586, 32, max_norm=32**.5)
        self.move_embed = nn.Embedding(955, 32, max_norm=32**.5)
        self.pokemon_proj = nn.Linear(TOKEN_FIELDS + 6 * 31, 256)
        self.cls_token = nn.Parameter(torch.zeros((1, 1, 256)))
        layer = nn.TransformerEncoderLayer(256, 4, dim_feedforward=256, dropout=0.,
                                           batch_first=True, norm_first=True)
        self.pokemon_encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.action_net = nn.Linear(256, ACTIONS_PER_SLOT * 2)

    def forward(self, fields):
        if fields.ndim != 3 or fields.shape[1:] != (TEAM_TOKENS, TOKEN_FIELDS):
            raise ValueError("Expected 12 VGC-Bench Pokémon tokens of 578 fields")
        start = INDEX_OFFSET
        network_input = torch.cat((fields[..., :start],
                                   self.ability_embed(fields[..., start].long()),
                                   self.item_embed(fields[..., start + 1].long()),
                                   self.move_embed(fields[..., start + 2:start + 6].long()).flatten(-2),
                                   fields[..., start + 6:]), dim=-1)
        tokens = torch.cat((self.cls_token.expand(len(fields), -1, -1), self.pokemon_proj(network_input)), dim=1)
        return self.action_net(self.pokemon_encoder(tokens)[:, 0]).unflatten(-1, (2, ACTIONS_PER_SLOT))


def load_reviewed_actor(path):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != BC_SHA256:
            raise ValueError("Checkpoint differs from the publisher's verified BC epoch 100 archive")
    with ZipFile(path) as archive:
        weights = torch.load(BytesIO(archive.read("policy.pth")), weights_only=True, map_location="cpu")
    prefix = "pi_features_extractor."
    actor_weights = {name.removeprefix(prefix): value for name, value in weights.items()
                     if name.startswith((prefix, "action_net."))}
    actor = BehaviorCloningActor()
    actor.load_state_dict(actor_weights, strict=True)
    return actor.eval()


def choose_course_action(logits, decision, team_order, move_order):
    """Apply upstream deterministic slot order to the course's legal joint menu.

    The caller supplies the own-team and move order used to create the tokens.
    The legal menu supplies targets, disabled moves, and shared switch rules.
    """
    if decision.phase != BATTLE or tuple(logits.shape) != (2, ACTIONS_PER_SLOT):
        raise ValueError("Expected two VGC-Bench logit rows and a Battle decision")
    scores = logits.detach().cpu().tolist()
    team = [ident(species) for species in team_order]
    slots = ("slot_0", "slot_1")
    moves = [list(ids) for ids in move_order]
    for i, slot in enumerate(slots):
        legal_moves = {action[slot]["move_id"] for action in decision.actions if action[slot]["type"] == "move"}
        if len(legal_moves) == 1 and not legal_moves.issubset(moves[i]):
            moves[i] = list(legal_moves)

    def encode(slot, index):
        if slot["type"] == "pass":
            return 0
        if slot["type"] == "switch":
            return 1 + team.index(ident(slot["species"]))
        position, target = moves[index].index(slot["move_id"]), slot["target"]
        if position >= 4 or not -2 <= target <= 2:
            raise ValueError("Course move has no base VGC-Bench index")
        return 7 + 5 * position + target + 2

    def priority(action):
        left, right = (encode(action[slot], i) for i, slot in enumerate(slots))
        return scores[0][left], -left, scores[1][right], -right

    if not 1 <= len(team) <= 6:
        raise ValueError("Expected the actor's own active-team ordering")
    return max(decision.actions, key=priority)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    actor = load_reviewed_actor(args.checkpoint)
    with torch.inference_mode():
        output = actor(torch.zeros((1, TEAM_TOKENS, TOKEN_FIELDS)))
    if not torch.isfinite(output).all():
        raise ValueError("Checkpoint produced non-finite logits")
    print({"sha256": BC_SHA256, "actor_parameters": sum(p.numel() for p in actor.parameters()),
           "synthetic_io_contract": list(output.shape)})


if __name__ == "__main__":
    main()
