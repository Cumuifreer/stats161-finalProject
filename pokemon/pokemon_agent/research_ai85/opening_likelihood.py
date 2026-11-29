"""Predict opponent four-plus-lead deployments from pre-Preview public rosters."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..battle_league import configure_torch
from ..combination_preview import distinct_options, encode_team, signature
from ..combination_space import CardSpace
from ..draft85 import deployment
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..sim import fingerprint
from ..tactics import tactical_actions


RIVALS = {"quicksilver-public", "ace-code", "pivot", "champion"}


class DeploymentLikelihood(nn.Module):
    def __init__(self, cards, hidden=96, depth=2):
        super().__init__()
        self.cards = nn.Embedding(cards, hidden)
        self.side = nn.Parameter(torch.randn(2, 1, hidden) * .03)
        self.draft_rank = nn.Parameter(torch.randn(6, hidden) * .03)
        layer = nn.TransformerEncoderLayer(hidden, 4, hidden * 2, dropout=.17, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.read = nn.Sequential(nn.LayerNorm(hidden * 3 + 1), nn.Linear(hidden * 3 + 1, hidden),
                                  nn.SiLU(), nn.Dropout(.14), nn.Linear(hidden, 1))

    def forward(self, teams, role_masks, tactical):
        view = self.cards(teams) + self.side + self.draft_rank
        view = self.context(view.flatten(1, 2))
        front = role_masks[..., 0]
        back = role_masks[..., 1]
        leads = torch.bmm(front, view[:, :6]) * .5
        reserve = torch.bmm(back, view[:, :6]) * .5
        rival = view[:, 6:].mean(1).unsqueeze(1).expand_as(leads)
        return self.read(torch.cat((leads, reserve, rival, tactical), dim=-1)).squeeze(-1) - tactical.squeeze(-1)


def encode(decision, space):
    teams = [encode_team(space, decision.observation, key) for key in ("team", "opponent_team")]
    species = [mon["species"] for mon in decision.observation["team"]]
    labels = list(distinct_options(decision))
    ranked = list(dict.fromkeys(signature(action) for action in tactical_actions(decision)))
    ordinal = {label: number for number, label in enumerate(ranked)}
    roles = [[[name in leads, name in bring and name not in leads] for name in species] for bring, leads in labels]
    tactical = [[np.log1p(ordinal[label]) / 2.5] for label in labels]
    return teams, roles, tactical, labels


def development_sources():
    root = Path("benchmark_results")
    for path in sorted(root.rglob("*.json")):
        name = path.as_posix().lower()
        if any(term in name for term in ("blind", "smoke", "research-ai85")):
            continue
        if any(term in name for term in ("dev", "qualification", "ablation", "matched")):
            yield path


def examples(cards, space):
    indexed = {card["card_id"]: card for card in cards}
    seen, features, rows, sources = set(), {}, [], {}
    for path in development_sources():
        evidence = read(path)
        if not isinstance(evidence, dict) or not isinstance(evidence.get("records"), dict):
            continue
        pools = evidence.get("pools")
        if not isinstance(pools, dict):
            continue
        count = 0
        for root, block in evidence["records"].items():
            if root not in pools or not isinstance(block, dict):
                continue
            for rival in RIVALS.intersection(block):
                for game in block[rival]:
                    if not isinstance(game, dict) or not {"actor", "roster", "lineups"}.issubset(game):
                        continue
                    mine = game["actor"]
                    foe = "p1" if mine == "p2" else "p2"
                    own, other = (tuple(game["roster"][seat]) for seat in (foe, mine))
                    label = signature(game["lineups"][foe])
                    group = pools[root]
                    identity = group, rival, own, other, label
                    if identity in seen:
                        continue
                    seen.add(identity)
                    key = own, other
                    if key not in features:
                        teams = [[indexed[card] for card in roster] for roster in key]
                        features[key] = encode(deployment(*teams), space)
                    teams, roles, tactical, labels = features[key]
                    rows.append((group, rival, teams, roles, tactical, labels.index(label)))
                    count += 1
        if count:
            sources[path.as_posix()] = dict(rows=count, sha256=sha256(path.read_bytes()).hexdigest())
    return rows, sources


@torch.inference_mode()
def assess(model, data):
    teams, roles, tactical, actual = data
    logits = torch.cat([model(*parts) for parts in zip(*(field.split(128) for field in (teams, roles, tactical)), strict=True)])
    return dict(nll=F.cross_entropy(logits, actual).item(),
                top1=(logits.argmax(1) == actual).float().mean().item(),
                top5=(logits.topk(5, dim=1).indices == actual[:, None]).any(1).float().mean().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Use a fresh output and a positive epoch count")
    configure_torch()
    torch.manual_seed(810025)
    cards = read(CATALOG)
    space = CardSpace(cards)
    started = perf_counter()
    rows, sources = examples(cards, space)
    device = torch.device("cuda")
    partitions = [[row for row in rows if (int(row[0][:8], 16) % 7 == 0) == held] for held in (False, True)]
    sets = [[torch.tensor(np.asarray(value), dtype=dtype, device=device)
             for value, dtype in zip(zip(*(row[2:] for row in partition), strict=True),
                                     (torch.long, torch.float32, torch.float32, torch.long), strict=True)]
            for partition in partitions]
    collected = perf_counter() - started
    network = dict(cards=len(cards))
    model = DeploymentLikelihood(**network).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.06, fused=True)
    started = perf_counter()
    train, held = sets
    baseline = -held[2].squeeze(-1)
    prior = dict(nll=F.cross_entropy(baseline, held[-1]).item(),
                 top1=(baseline.argmax(1) == held[-1]).float().mean().item(),
                 top5=(baseline.topk(5, 1).indices == held[-1][:, None]).any(1).float().mean().item())
    save(args.output / "config.json", dict(network=network, catalog=fingerprint(cards), sources=sources))
    print(dict(train=len(train[0]), held=len(held[0]), tactical=prior), flush=True)
    best, epoch_best, history = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for index in torch.randperm(len(train[0]), device=device).split(128):
            teams, roles, tactical, actual = [field[index] for field in train]
            logits = model(teams, roles, tactical)
            objective = F.cross_entropy(logits, actual, label_smoothing=.05)
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        current = dict(epoch=epoch, **assess(model.eval(), held))
        print(current, flush=True)
        history.append(current)
        if current["nll"] < best:
            best, epoch_best = current["nll"], epoch
            torch.save(model.state_dict(), args.output / "state_dict.pt")
        if epoch - epoch_best >= 10:
            break
    save(args.output / "training.json", dict(history=history, best_epoch=epoch_best,
        partitions=[dict(pools=len({row[0] for row in block}), policies=dict(Counter(row[1] for row in block)))
                    for block in partitions], tactical=prior, collect_seconds=collected,
        fit_seconds=perf_counter()-started, parameters=sum(p.numel() for p in model.parameters())))


if __name__ == "__main__":
    main()
