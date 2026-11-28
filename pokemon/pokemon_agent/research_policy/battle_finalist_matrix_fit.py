"""Compare pooled and reply-conditioned terminal heads at matching budgets."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..game import ident
from ..sim import SEATS
from .battle_finalist_fit import MAX_OPTIONS
from .battle_finalist_head import HEAD_MARGIN, encode
from .battle_finalist_matrix import CONTROLLERS
from .battle_finalist_matrix_audit import load_panel, paired_effects
from .native_preview_search import ALTERNATE, ANCHOR
from .pikapro_entities import EntityPolicy
from .pikapro_league import load_policy
from .terminal_gate_audit import digest


ARMS = ("pooled", "conditioned")
UPDATES = 600
BATCH = 128
SEED = 20261128


class TerminalHead(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 1))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, features):
        values = self.net(features).squeeze(-1)
        return (values - values[:, :1]).tanh()


class Context:
    def __init__(self, cards):
        self.species = {name: i for i, name in enumerate(sorted({ident(card["species"]) for card in cards}))}
        keys = {("move", ident(move)) for card in cards for move in card["moves"]}
        keys.update(("switch", name) for name in self.species)
        self.actions = {key: i for i, key in enumerate(sorted(keys))}
        self.slot_width = len(self.actions) + 2
        self.width = len(self.species) + 2 * self.slot_width + len(CONTROLLERS) + 1

    def features(self, lineup, reply, controller, probability):
        row = np.zeros(self.width, dtype=np.float32)
        for species in lineup:
            row[self.species[species]] = 1.
        for index in (0, 1):
            slot = reply[f"slot_{index}"]
            key = slot["type"], ident(slot.get("move_id", slot.get("species", "")))
            start = len(self.species) + index * self.slot_width
            row[start + self.actions.get(key, len(self.actions))] = 1.
            row[start + self.slot_width - 1] = slot.get("target", 0) / 2.
        row[-len(CONTROLLERS)-1 + controller] = 1.
        row[-1] = probability
        return row


def pad(row):
    return list(row) + [row[0]] * (MAX_OPTIONS - len(row))


def table(frames, context, device):
    data = {k: [] for k in ("mask", "eligible", "local", "weight", "condition", "owner", "target")}
    for i, row in enumerate(frames):
        difference, weights, allowed, _ = paired_effects(row)
        count = len(allowed)
        data["mask"].append(np.arange(MAX_OPTIONS) < count)
        data["eligible"].append(np.pad(allowed, (0, MAX_OPTIONS-count)))
        world_local = np.asarray(row["search"], dtype=np.float32)
        if world_local.shape != (len(row["worlds"]), count) or not np.isfinite(world_local).all():
            raise ValueError("Search margins must agree with the public worlds")
        reply_index = 0
        for world, local in zip(row["worlds"], world_local, strict=True):
            odds = np.asarray(world["weights"])
            foe = world["public_lineups"][1 - SEATS.index(row["seat"])]
            for reply, prob in zip(world["replies"], odds / odds.sum(), strict=True):
                for c in range(len(CONTROLLERS)):
                    data["local"].append(pad(local))
                    data["weight"].append(weights[reply_index] / len(CONTROLLERS))
                    data["condition"].append(context.features(foe, reply, c, prob))
                    data["owner"].append(i)
                    data["target"].append(pad(difference[:, reply_index, c, :]))
                reply_index += 1
    tensors = {key: torch.from_numpy(np.asarray(rows)).to(device) for key, rows in data.items()}
    for key in ("weight", "target", "local"):
        tensors[key] = tensors[key].float()
    tensors["obs"] = torch.tensor([row["obs"] for row in frames], dtype=torch.float32, device=device)
    tensors["action"] = torch.tensor([pad(row["indices"]) for row in frames], dtype=torch.long, device=device)
    return tensors


def aggregate(values, data):
    totals = values.new_zeros((len(data["obs"]), *values.shape[1:]))
    shape = (-1,) + (1,) * (values.ndim - 1)
    return totals.index_add_(0, data["owner"], values * data["weight"].view(shape))


def inputs(common, data, subset, arm):
    static = common[data["owner"][subset]]
    condition = data["condition"][subset]
    local = data["local"][subset]
    if arm == "pooled":
        condition, local = torch.zeros_like(condition), torch.zeros_like(local)
    return torch.cat((static, condition[:, None].expand(-1, MAX_OPTIONS, -1), local[:, :, None]), dim=-1)


def group_effect(meta, gains):
    pools = {}
    for row, gain in zip(meta, gains, strict=True):
        pools.setdefault(row["pool"], []).append(gain)
    means = list(map(mean, pools.values()))
    return {"pools": len(means), "gain": mean(means), "paired_pool_ci95": mean_ci(means)}


@torch.inference_mode()
def assess(head, common, data, meta, arm):
    rows = torch.arange(len(data["target"]), device=common.device)
    estimate = torch.cat([head(inputs(common, data, batch, arm)) for batch in rows.split(256)])
    predicted = aggregate(estimate, data)
    actual = aggregate(data["target"], data)
    best, chosen = predicted.masked_fill(~data["eligible"], -torch.inf).max(1)
    chosen = torch.where(best >= HEAD_MARGIN, chosen, 0)
    played = actual[torch.arange(len(chosen), device=common.device), chosen]
    mask = data["mask"].clone()
    mask[:, 0] = False
    chosen_cpu, played_cpu = chosen.tolist(), played.tolist()
    families = sorted({row["opponent"] for row in meta})
    effects = played.mean(1).tolist()
    return {
        "mae": float((predicted[mask] - actual.mean(-1)[mask]).abs().mean()),
        "zero_effect_mae": float(actual.mean(-1)[mask].abs().mean()),
        "changed": int(chosen.count_nonzero()), "frames": len(meta),
        "two_fresh_draw_pairs": [group_effect(meta, [mean(values[j:j+2]) for values in played_cpu]) for j in (0, 2)],
        "effect": group_effect(meta, effects),
        "by_opponent": {name: group_effect([row for row in meta if row["opponent"] == name],
                        [effect for row, effect in zip(meta, effects, strict=True) if row["opponent"] == name])
                        | {"changed": sum(bool(pick) for row, pick in zip(meta, chosen_cpu, strict=True)
                                          if row["opponent"] == name)} for name in families},
    }


def optimize(body, frames, tables, roots, arm, updates, batch):
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    train, held = (tables[key] for key in ("train", "held"))
    common = {}
    for key, data in tables.items():
        common[key] = encode(body, frames[key], data["obs"], data["action"])
    x, x_held = common["train"], common["held"]
    torch.manual_seed(SEED)
    head = TerminalHead(x.shape[-1] + train["condition"].shape[-1] + 1).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=8e-4, weight_decay=.05)
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    selected = torch.tensor([row["pool"] in roots[row["opponent"]] for row in frames["train"]], device="cuda")
    probability = train["weight"] * selected[train["owner"]]
    target = train["target"][:, :, :2].mean(-1)
    if arm == "pooled":
        target = aggregate(target, train)[train["owner"]]
    mask = train["mask"][train["owner"]]
    mask[:, 0] = False
    for _ in range(updates):
        sample = torch.multinomial(probability, batch, replacement=True, generator=rng)
        valid = mask[sample]
        predicted = head(inputs(x, train, sample, arm))
        error = (predicted[valid] - target[sample][valid]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), .8)
        optimizer.step()
    torch.cuda.synchronize()
    cost = {"seconds_with_encoder": perf_counter() - started, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "train_frames": int(selected.count_nonzero()), "trainable_parameters": sum(p.numel() for p in head.parameters())}
    return head, assess(head.eval(), x_held, held, frames["held"], arm) | cost


def fit(args):
    if args.output.exists() or min(args.updates, args.batch) < 1:
        raise ValueError("Use fresh output and a positive training budget")
    torch.set_num_threads(1)
    frames = {"train": [], "held": []}
    pools = {"train": {}, "held": {}}
    seen, paths = set(), [Path(__file__), CATALOG, Path(__file__).with_name("battle_finalist_head.py"),
                          Path(__file__).with_name("battle_finalist_matrix_audit.py")]
    for path in args.panel:
        registered, _, matches = load_panel(path, seen)
        paths.extend(path / name for name in ("registration.json", "report.json"))
        fold, source = registered["split"], registered["opponent"]
        pools[fold].setdefault(source, []).extend(matches)
        for root, match in matches.items():
            frames[fold].extend(row | {"opponent": source, "pool": root}
                                for record in match.values() for row in record["frames"])
    if not all(frames.values()) or pools["train"].keys() & pools["held"].keys():
        raise ValueError("Use separate training and held opponent sources")
    comparisons = {name: {source: sorted(roots, key=int)[:len(roots)//2] if name == "half" else sorted(roots, key=int)
                          for source, roots in pools["train"].items()} for name in ("half", "full")}
    starts = (ANCHOR, ALTERNATE)
    paths.extend(path.parent / "config.json" for path in starts)
    paths.extend(starts)
    hashes = {str(path): digest(path) for path in paths}
    save(args.output / "registration.json", {"method": "offline two-draw conditional terminal regression",
         "input_sha256": hashes, "training_roots": comparisons, "held_roots": pools["held"], "seed": SEED,
         "arms": ARMS, "updates": args.updates, "batch": args.batch, "threshold": HEAD_MARGIN, "api_attempts": 0})
    context = Context(read(CATALOG))
    allowed = np.asarray(read(ANCHOR.parent / "config.json")["action_indices"])
    tensors = {fold: table(group, context, "cuda") for fold, group in frames.items()}
    report = {}
    for start in starts:
        body, _ = load_policy(start, allowed, "cuda")
        if type(body) is not EntityPolicy:
            raise ValueError("Expected a pretrained dense entity backbone")
        body.eval()
        width = body.policy.in_features
        for size, roots in comparisons.items():
            for arm in ARMS:
                head, stats = optimize(body, frames, tensors, roots, arm, args.updates, args.batch)
                name = f"{width}-{size}-{arm}"
                report[name] = stats | {"encoder_parameters": sum(p.numel() for p in body.parameters())}
                folder = args.output / name
                save(folder / "config.json", {"start": str(start), "encoder_sha256": hashes[str(start)],
                     "encoder_width": width, "context_inputs": context.width, "arm": arm, "train_roots": roots})
                torch.save(head.state_dict(), folder / "head.pt")
                print(name, stats["changed"], stats["effect"], flush=True)
        del body
    if {str(path): digest(path) for path in paths} != hashes:
        raise RuntimeError("A model study input changed")
    save(args.output / "report.json", {"models": report, "positions": {k: len(v) for k, v in frames.items()},
         "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--batch", type=int, default=BATCH)
    fit(parser.parse_args())
