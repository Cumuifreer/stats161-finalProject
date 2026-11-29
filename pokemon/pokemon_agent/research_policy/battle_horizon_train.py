"""End-to-end Battle value learning with matched future-tactics supervision."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..sim import fingerprint
from . import battle_horizons, pikapro_entities, pikapro_imitation, pikapro_league
from .battle_horizons import HORIZONS, TARGETS
from .pikapro_selfplay import masked
from .terminal_gate_audit import digest


AUXILIARY = {"outcome": 0., "tactics": .75}
LR = 8e-5


class HorizonPolicy(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body
        if type(body) is not pikapro_entities.EntityPolicy:
            raise ValueError("Expected the dense public entity backbone")
        self.slots = nn.Embedding(pikapro_entities.SLOT_CHOICES, 48)
        self.state = nn.Linear(body.policy.in_features, 128)
        self.joint = nn.Sequential(nn.Linear(224, 128), nn.LayerNorm(128), nn.GELU())
        self.residual = nn.Linear(128, 1)
        self.future = nn.Linear(128, len(HORIZONS) * len(TARGETS))
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def action_context(self, context, actions):
        side = pikapro_entities.SLOT_CHOICES
        left = self.slots(actions // side)
        right = self.slots(actions % side)
        state = self.state(context).unsqueeze(1).expand(-1, actions.shape[1], -1)
        return self.joint(torch.cat((state, left, right), dim=-1))

    def forward(self, obs, actions):
        context = self.body.context(obs)
        value = self.body.value(context)
        joint = self.action_context(context, actions)
        return self.body.policy(context), value.squeeze(1), value + self.residual(joint).squeeze(-1), self.future(joint)

    def probabilities(self, obs, actions):
        context = self.body.context(obs)
        joint = self.action_context(context, actions)
        return (self.body.value(context) + self.residual(joint).squeeze(-1)).sigmoid()


def load_data(path, device):
    registration = read(path / "registration.json")
    manifest, arrays = pikapro_imitation.load_data(path)
    pools = manifest["pools"]
    if (registration["pools"] != pools or registration["catalog"] != fingerprint(read(CATALOG))
            or registration["horizons"] != list(HORIZONS) or registration["tactical_targets"] != list(TARGETS)
            or manifest["counts"]["games"] != len(pools) * 2 or len(set(pools.values())) != len(pools)):
        raise ValueError("A completed registered trajectory corpus is required")
    if (len({(int(root), int(seat), int(turn)) for root, seat, turn in
             zip(*(arrays[name] for name in ("root", "seat", "turn")), strict=True)}) != len(arrays["root"])
            or np.any(arrays["turn"] <= 0) or np.any(arrays["label"] >= pikapro_entities.SLOT_CHOICES**2)
            or not np.isfinite(arrays["future"]).all() or np.any(np.abs(arrays["future"]) > 1)
            or np.any(arrays["future"][~arrays["future_observed"]] != 0)
            or not np.isin(arrays["result"], (-1, 0, 1)).all()):
        raise ValueError("Trajectory target or regular Battle turn drifted")
    roots = list(map(int, pools))
    order = {root: i for i, root in enumerate(roots)}
    rank = np.asarray([order[int(root)] for root in arrays["root"]])
    count = registration["train_pools"]
    held = rank >= count
    if not np.array_equal(held, arrays["held"].astype(bool)):
        raise ValueError("Pool split differs from registration")
    data = {key: torch.as_tensor(arrays[key], dtype=dtype, device=device)
            for key, dtype in (("obs", torch.float16), ("mask", torch.bool), ("label", torch.long),
                               ("result", torch.float32), ("future", torch.float32), ("future_observed", torch.bool))}
    subsets = {"quarter": np.flatnonzero(rank < max(1, count // 4)), "full": np.flatnonzero(~held),
               "held": np.flatnonzero(held)}
    return registration, manifest, arrays, data, subsets


def group_mean(values, roots):
    unique, inverse, counts = np.unique(roots, return_inverse=True, return_counts=True)
    average = np.bincount(inverse, weights=values) / counts
    return dict(zip(map(int, unique), average.tolist(), strict=True))


@torch.inference_mode()
def assess(model, data, subset, arrays, names, batch):
    model.eval()
    metrics = {}
    for indices in torch.as_tensor(subset, device=data["obs"].device).split(batch):
        item = {key: value[indices] for key, value in data.items()}
        action = item["label"]
        policy, value, q, future = model(item["obs"].float(), action[:, None])
        value, q = value.float().sigmoid(), q[:, 0].float().sigmoid()
        result = (item["result"] + 1) / 2
        policy = masked(policy, item["mask"])
        discrepancy = (future[:, 0].reshape_as(item["future"]) / 4 - item["future"]).abs()
        for key, values in (("policy_nll", F.cross_entropy(policy, action, reduction="none")),
                            ("state_brier", (value - result).square()), ("action_brier", (q - result).square()),
                            ("future_abs", discrepancy)):
            metrics.setdefault(key, []).append(values.cpu().numpy())
    metrics = {k: np.concatenate(v) for k, v in metrics.items()}
    roots, family, observed = (arrays[name][subset] for name in ("root", "family", "future_observed"))
    groups = {}
    for name, select in [("all", np.ones(len(roots), dtype=bool)),
                         *((name, family == i) for i, name in enumerate(names))]:
        chosen = {key: group_mean(metrics[key][select], roots[select])
                  for key in ("state_brier", "action_brier", "policy_nll")}
        groups[name] = {key: float(np.mean(list(value.values()))) for key, value in chosen.items() if value}
        groups[name]["pools"] = len(chosen["action_brier"])
        groups[name]["rows"] = int(select.sum())
        groups[name]["future_mae"] = {
            str(step): {target: float(metrics["future_abs"][select & observed[:, i], i, j].mean())
                        for j, target in enumerate(TARGETS)}
            for i, step in enumerate(HORIZONS) if (select & observed[:, i]).any()}
    per_pool = group_mean(metrics["action_brier"], roots)
    return groups, per_pool


def train(model, data, arrays, subsets, names, args, arm, split):
    device = data["obs"].device
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    sampler = torch.Generator(device=device).manual_seed(args.seed)
    eligible = torch.as_tensor(subsets[split], device=device)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started, elapsed = perf_counter(), 0.
    points = []
    for step in range(1, args.updates + 1):
        model.train()
        indices = eligible[torch.randint(len(eligible), (args.batch,), device=device, generator=sampler)]
        item = {key: field[indices] for key, field in data.items()}
        action = item["label"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            policy, state, q, future = model(item["obs"].float(), action[:, None])
            result = (item["result"] + 1) / 2
            actor = F.cross_entropy(masked(policy, item["mask"]), action)
            value = F.binary_cross_entropy_with_logits(state, result)
            action_value = F.binary_cross_entropy_with_logits(q[:, 0], result)
            outcome = F.smooth_l1_loss(future[:, 0].reshape_as(item["future"]), 4 * item["future"],
                                       reduction="none", beta=.35).mean(dim=-1)
            observed = item["future_observed"]
            auxiliary = (outcome * observed).sum() / observed.sum().clamp_min(1)
            loss = .25 * actor + value + action_value + AUXILIARY[arm] * auxiliary
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % args.interval == 0 or step == args.updates:
            torch.cuda.synchronize()
            elapsed += perf_counter() - started
            result, scores = assess(model, data, subsets["held"], arrays, names, args.batch)
            points.append({"update": step, "seconds": elapsed, "held": result})
            print(arm, split, step, round(elapsed, 2), result["all"], flush=True)
            started = perf_counter()
    return {"points": points, "brier_by_pool": scores, "seconds": elapsed, "draws": args.batch * args.updates,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--start", action="append", type=Path, required=True)
    parser.add_argument("--quarter-width", action="append", type=int, default=[])
    parser.add_argument("--quarter-only-width", action="append", type=int, default=[],
                        help="Omit the full-data repeat when an earlier locked cohort completed")
    parser.add_argument("--export-width", type=int, help="Export this full-data width's Battle policy heads")
    for name, default in (("updates", 1500), ("batch", 192), ("interval", 500), ("seed", 25090407)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if args.output.exists() or min(args.updates, args.batch, args.interval) <= 0:
        parser.error("Use a new output directory and positive counts")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    registration, manifest, arrays, tensors, sets = load_data(args.data, device)
    widths = [read(path.parent / "config.json")["network"]["width"] for path in args.start]
    if len(set(widths)) != len(widths) or not set(args.quarter_only_width) <= set(args.quarter_width) <= set(widths):
        parser.error("Use distinct widths and declare every quarter-only width in the quarter-data set")
    if args.export_width is not None and (args.export_width not in widths or args.export_width in args.quarter_only_width):
        parser.error("A Battle export needs a trained full-data width")
    sources = (Path(__file__), Path(battle_horizons.__file__), Path(pikapro_entities.__file__),
               Path(pikapro_imitation.__file__), Path(pikapro_league.__file__), args.data / "registration.json",
               args.data / "completed.json", *args.start, *(p.parent / "config.json" for p in args.start))
    lock = {str(path): digest(path) for path in sources}
    plan = {"inputs": lock, "seed": args.seed, "updates": args.updates, "batch": args.batch, "lr": LR,
            "arms": AUXILIARY, "widths": widths, "quarter_widths": args.quarter_width,
            "quarter_only_widths": args.quarter_only_width,
            "battle_export_width": args.export_width,
            "observations": {key: len(indices) for key, indices in sets.items()},
            "scope": "executed regular Battle moves, internal held development pools, fixed final update",
            "hardware": torch.cuda.get_device_name(), "api_cost_usd": 0}
    save(args.output / "registration.json", plan)
    report = {}
    for checkpoint, width in zip(args.start, widths, strict=True):
        splits = []
        if width not in args.quarter_only_width:
            splits.append("full")
        if width in args.quarter_width:
            splits.append("quarter")
        for split in splits:
            cohort = {}
            for arm in AUXILIARY:
                label = f"w{width}-{split}-{arm}"
                print(label, flush=True)
                torch.manual_seed(args.seed)
                body, config = pikapro_league.load_policy(checkpoint, np.asarray(manifest["action_indices"]), device)
                if config.get("typing", "legacy") != "legacy":
                    raise ValueError("Expected the original public observation layout")
                model = HorizonPolicy(body).to(device)
                stats = train(model, tensors, arrays, sets, registration["families"], args, arm, split)
                folder = args.output / label
                save(folder / "config.json", config | {"horizon_arm": arm, "split": split,
                     "total_parameters": sum(parameter.numel() for parameter in model.parameters())})
                weight = folder / "selected.pt"
                torch.save(model.state_dict(), weight)
                stats["checkpoint_sha256"] = digest(weight)
                if width == args.export_width and split == "full":
                    policy = folder / "policy.pt"
                    torch.save(body.state_dict(), policy)
                    stats["battle_policy_sha256"] = digest(policy)
                cohort[arm] = stats
                del model, body
            control, treatment = (cohort[arm]["brier_by_pool"] for arm in AUXILIARY)
            differences = [control[pool] - treatment[pool] for pool in control]
            cohort["tactics_minus_outcome_brier_improvement"] = {
                "difference": float(np.mean(differences)), "pool_ci95": mean_ci(differences)}
            name = f"w{width}-{split}"
            report[name] = cohort
            save(args.output / f"{name}.json", cohort)
    if any(digest(Path(path)) != checksum for path, checksum in lock.items()):
        raise RuntimeError("A locked horizon training input changed")
    save(args.output / "report.json", {"arms": report, "scope": plan["scope"]})


if __name__ == "__main__":
    main()
