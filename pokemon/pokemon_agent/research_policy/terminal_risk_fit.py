"""Fit a conditional terminal payoff head on a frozen joint-action backbone."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..battle_league import configure_torch
from ..draft_league import read, save
from .joint_reply_net import JointReplyNetwork, batches
from .terminal_gate_audit import digest, estimate


FIELDS = ("state", "actions", "enemy_state", "replies", "analytic", "terminal", "turn", "root", "family", "seat")


class PayoffHead(nn.Module):
    def __init__(self, vector_width, followups):
        super().__init__()
        combined = 4 * vector_width
        self.predict = nn.Sequential(nn.LayerNorm(combined), nn.Linear(combined, vector_width), nn.SiLU(),
                                     nn.Dropout(.12), nn.Linear(vector_width, vector_width), nn.SiLU(),
                                     nn.Linear(vector_width, followups))

    def forward(self, context, ours, theirs):
        size = (len(context), ours.shape[1], theirs.shape[1], ours.shape[-1])
        us = ours[:, :, None, :].expand(size)
        them = theirs[:, None, :, :].expand(size)
        board = context[:, None, None, :].expand(size)
        return self.predict(torch.cat((board, us, them, us * them), dim=-1))


def load_tables(path):
    registration = read(path / "pools.json")
    completed = read(path / "completed.json")
    rows = {field: [] for field in FIELDS}
    for shard, facts in completed["shards"].items():
        file = path / shard
        if digest(file) != facts["sha256"]:
            raise ValueError(f"Changed table {file}")
        with np.load(file, allow_pickle=False) as table:
            for field in FIELDS:
                rows[field].append(table[field])
    data = {field: np.concatenate(parts) for field, parts in rows.items()}
    if len(data["state"]) != completed["counts"]["labeled_positions"] or list(data["terminal"].shape[1:]) != registration["terminal_table"]:
        raise ValueError("The labeled turn count or payoff axes changed")
    if len(set(zip(data["root"], data["seat"], strict=True))) != len(data["root"]):
        raise ValueError("Duplicate source table for a seat")
    registered = registration["pools"]
    family = registration["families"].index(registration["unseen_family"])
    unmatched = data["family"] == family
    hashes = np.asarray([int(registered[str(i)][:12], 16) % 20 for i in data["root"]])
    partitions = {name: np.flatnonzero(mask) for name, mask in (
        ("train", ~unmatched & (hashes < 14)), ("calibrate", ~unmatched & (hashes >= 14) & (hashes < 17)),
        ("hold_pools", ~unmatched & (hashes >= 17)), ("hold_family", unmatched),
    )}
    if any(len(positions) == 0 for positions in partitions.values()):
        raise ValueError("All four payoff-table splits need labeled turns")
    return data, partitions, registration


@torch.no_grad()
def project(backbone, data, device):
    result = []
    backbone.eval()
    for offset in range(0, len(data["state"]), 384):
        group = slice(offset, offset + 384)
        state, actions, enemy, replies = (torch.as_tensor(data[name][group], dtype=torch.float32, device=device)
                                          for name in ("state", "actions", "enemy_state", "replies"))
        result.append((backbone.context(state) - backbone.context(enemy), backbone.proposal(actions),
                       backbone.proposal(replies)))
    return tuple(torch.cat(columns) for columns in zip(*result, strict=True))


def loss_for(logits, wins):
    absolute = F.binary_cross_entropy_with_logits(logits, wins)
    difference = logits[:, :, 1:] - logits[:, :, :1]
    target = .5 + .5 * (wins[:, :, 1:] - wins[:, :, :1])
    return absolute + .25 * F.binary_cross_entropy_with_logits(difference, target)


@torch.inference_mode()
def score_model(model, features, indices):
    model.eval()
    return torch.cat([model(*(tensor[group] for tensor in features)) for group in batches(indices, 128)])


def evaluate(predicted, data, indices):
    true = data["terminal"][indices].astype(np.float32)
    own = np.arange(true.shape[1])[None, :]
    row = np.arange(len(indices))[:, None]
    learned = predicted.mean(axis=-1).argmin(axis=2)
    baseline = data["analytic"][indices].argmax(axis=2)
    paired = true[row, own, baseline] - true[row, own, learned]
    candidates_changed = (learned != baseline).any(axis=1)
    probability = np.clip(predicted, 1e-6, 1 - 1e-6)
    average = true.mean(axis=-1)
    head_to_head = estimate(data["root"][indices], paired.transpose(0, 3, 1, 2).reshape(len(indices), -1), candidates_changed)
    return {"single_branch_nll": float(-np.mean(average * np.log(probability) + (1 - average) * np.log1p(-probability))),
            "brier_on_terminal_draws": float(np.mean((predicted[..., None] - true) ** 2)),
            "terminal_risk_vs_analytic": head_to_head,
            "terminal_risk_by_continuation": [estimate(data["root"][indices], paired[:, :, i].transpose(0, 2, 1).reshape(len(indices), -1),
                candidates_changed) for i in range(true.shape[3])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "parent", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Use a fresh output and a positive epoch count")
    configure_torch()
    torch.manual_seed(38692031)
    random = np.random.default_rng(38692031)
    device = torch.device(args.device)
    start = perf_counter()
    data, partitions, source = load_tables(args.source)
    parent_files = {file: digest(args.parent / file) for file in ("state_dict.pt", "config.json")}
    network = read(args.parent / "config.json")["network"]
    backbone = JointReplyNetwork(**network).to(device)
    backbone.load_state_dict(torch.load(args.parent / "state_dict.pt", weights_only=True, map_location="cpu"))
    features = project(backbone, data, device)
    del backbone
    wins = torch.as_tensor(data["terminal"].astype(np.float32).mean(axis=-1), device=device)
    head = PayoffHead(network["action_width"], len(source["followups"])).to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=.0009, weight_decay=.035)
    manifest = {"source": {name: digest(args.source / name) for name in ("pools.json", "completed.json")},
                "parent": str(args.parent), "parent_sha256": parent_files, "fit_code": digest(Path(__file__)),
                "followups": source["followups"], "head_params": sum(p.numel() for p in head.parameters()),
                "epochs": args.epochs, "splits": {name: {"positions": len(rows), "pools": len(set(data["root"][rows]))}
                    for name, rows in partitions.items()}}
    save(args.output / "registration.json", manifest)
    load_seconds = perf_counter() - start
    train, validation = partitions["train"], partitions["calibrate"]
    fit_start, best, best_at, curve, updates = perf_counter(), float("inf"), 0, [], 0
    for epoch in range(1, args.epochs + 1):
        head.train()
        for group in batches(random.permutation(train), 48):
            logits = head(*(tensor[group] for tensor in features))
            loss = loss_for(logits, wins[group])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.)
            optim.step()
            updates += 1
        val = float(loss_for(score_model(head, features, validation), wins[validation]))
        curve.append({"epoch": epoch, "validation_loss": val, "updates": updates})
        if val < best:
            best, best_at = val, epoch
            torch.save({k: v.detach().cpu() for k, v in head.state_dict().items()}, args.output / "state_dict.pt")
        if epoch - best_at >= 6:
            break
    head.load_state_dict(torch.load(args.output / "state_dict.pt", weights_only=True, map_location="cpu"))
    report = {name: evaluate(score_model(head, features, partitions[name]).sigmoid().cpu().numpy(), data, partitions[name])
              for name in ("hold_pools", "hold_family")}
    save(args.output / "training.json", {"curve": curve, "best_epoch": best_at, "held": report, "device": str(device),
        "load_seconds": load_seconds, "fit_and_report_seconds": perf_counter() - fit_start,
        "cuda_peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "weights_sha256": digest(args.output / "state_dict.pt")})
    for name, row in report.items():
        print(name, row["terminal_risk_vs_analytic"], flush=True)


if __name__ == "__main__":
    main()
