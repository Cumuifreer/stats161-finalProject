"""Fit a calibrated terminal head on frozen Battle representations and search margins."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from .battle_finalist_fit import MAX_OPTIONS, read_panels, tensors
from .native_preview_search import ANCHOR
from .pikapro_entities import EntityPolicy
from .pikapro_league import load_policy
from .terminal_gate_audit import digest


HEAD_MARGIN = .04


class TerminalHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * width + 3, 128), nn.LayerNorm(128), nn.GELU(),
                                 nn.Linear(128, 1))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, features):
        value = self.net(features).squeeze(-1)
        return (value - value[:, :1]).tanh()


@torch.no_grad()
def encode(body, frames, obs, actions):
    context = torch.cat([body.context(chunk) for chunk in obs.split(128)])
    raw = body.policy(context).gather(1, actions)
    reference = (raw - raw[:, :1]).div(3.).tanh()
    emb = F.normalize(body.policy.weight[actions], dim=-1) * body.policy.in_features**.5
    relative_emb = .5 * (emb - emb[:, :1])
    estimates = []
    for key in ("mean_search", "worst_search"):
        estimates.append(torch.tensor([row[key] + [0.] * (MAX_OPTIONS - len(row["indices"])) for row in frames],
                                      dtype=torch.float32, device=obs.device).clamp(-3., 3.))
    margins = torch.stack([reference, *estimates], dim=-1)
    return torch.cat((context[:, None].expand(-1, MAX_OPTIONS, -1), relative_emb, margins), dim=-1)


@torch.no_grad()
def assess(model, features, table, frames):
    _, _, valid, actual, eligible = table
    prediction = model(features)
    best, action = prediction.masked_fill(~eligible, -torch.inf).max(1)
    action = torch.where(best >= HEAD_MARGIN, action, 0)
    achieved = actual.gather(1, action[:, None]).squeeze(1).tolist()
    groups = {}
    for row, gain in zip(frames, achieved, strict=True):
        groups.setdefault(row["pool"], []).append(gain)
    differences = list(map(mean, groups.values()))
    return {"mae": float((prediction[valid] - actual[valid]).abs().mean()),
            "zero_effect_mae": float(actual[valid].abs().mean()),
            "selected_change": int(torch.count_nonzero(action)), "gain": mean(differences),
            "paired_ci95": mean_ci(differences)}


def fit(args):
    if args.output.exists() or len(set(args.start)) != len(args.start) or args.updates < 1:
        raise ValueError("Use a fresh output, distinct pretrained models and positive updates")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    allowed = np.asarray(read(ANCHOR.parent / "config.json")["action_indices"])
    frames, inputs, _ = read_panels(args.panel, allowed)
    tables = {key: tensors(rows, "cuda") for key, rows in frames.items()}
    train = frames["train"]
    families = {}
    for row in train:
        families.setdefault(row["opponent"], set()).add(row["pool"])
    sets = {rival: sorted(pools, key=int) for rival, pools in families.items()}
    pools = {name: {rival: group[:12] if name == "half" else group for rival, group in sets.items()}
             for name in ("half", "full")}
    source = {str(path): digest(path) for path in (Path(__file__), *inputs, *args.start,
              *(path.parent / "config.json" for path in args.start))}
    save(args.output / "registration.json", {"inputs": source, "scope": "independent shadow test, no real matches",
         "train_roots": pools, "updates": args.updates, "batch": 128, "margin": HEAD_MARGIN, "api_attempts": 0})
    output = {}
    for start in args.start:
        body, config = load_policy(start, allowed, "cuda")
        if type(body) is not EntityPolicy:
            raise ValueError("The calibrated residual head needs the dense entity backbone")
        width = body.policy.in_features
        if str(width) in output:
            raise ValueError("Use two distinct pretrained widths")
        features = {key: encode(body, value, *tables[key][:2]) for key, value in frames.items()}
        mask, values = tables["train"][2:4]
        report = {}
        for name, group in pools.items():
            candidates = torch.tensor([i for i, row in enumerate(train) if row["pool"] in group[row["opponent"]]],
                                      dtype=torch.long, device="cuda")
            torch.manual_seed(20261128)
            model = TerminalHead(width).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=.05)
            random = torch.Generator(device="cuda").manual_seed(20261128)
            started = perf_counter()
            for _ in range(args.updates):
                sample = candidates[torch.randint(len(candidates), (128,), device="cuda", generator=random)]
                predicted = model(features["train"][sample])[:, 1:]
                active = mask[sample, 1:]
                loss = (F.smooth_l1_loss(predicted, values[sample, 1:], beta=.10, reduction="none") *
                        active).sum() / active.sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
                optimizer.step()
            torch.cuda.synchronize()
            report[name] = assess(model.eval(), features["held"], tables["held"], frames["held"]) | {
                "seconds": perf_counter() - started, "train_positions": len(candidates),
                "trainable_parameters": sum(p.numel() for p in model.parameters())}
            folder = args.output / f"{width}-{name}"
            save(folder / "config.json", {"encoder": {"path": str(start), "sha256": source[str(start)], "config": config},
                 "train_roots": group, "width": width, "terminal_margin": HEAD_MARGIN})
            torch.save(model.state_dict(), folder / "head.pt")
        output[str(width)] = report
        print(width, report, flush=True)
    save(args.output / "report.json", {"models": output, "held_frames": len(frames["held"]),
         "updates": args.updates, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--start", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=300)
    fit(parser.parse_args())
