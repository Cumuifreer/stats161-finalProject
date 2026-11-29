"""Learn signed paired Battle outcomes at two capacities under matched CUDA sampling."""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..draft_league import read, save
from . import battle_action_effect_train as effects
from . import battle_horizon_train as horizon
from .pikapro_entities import EntityPolicy
from .pikapro_selfplay import masked
from .terminal_gate_audit import digest


SUPPORT = (-1., -.5, 0., .5, 1.)
OBJECTIVES = ("mean", "distribution")
BASE_FRAME = effects.frame
LR = 6e-5


def paired_frame(row, split, seat):
    frame = BASE_FRAME(row, split, seat)
    sampled = np.asarray(row["values"], dtype=np.float32)[..., 0]
    gaps = sampled[..., 1:] - sampled[..., :1]
    empirical = np.einsum("g,gran->an", np.asarray(row["weights"]), gaps[..., None] == SUPPORT)
    empirical /= sampled.shape[1]
    hist = np.zeros((len(frame["valid"]) - 1, len(SUPPORT)), dtype=np.float32)
    hist[:len(empirical)] = empirical
    mask = frame["valid"][1:]
    if not np.allclose(hist[mask].sum(1), 1.) or not np.isin(gaps, SUPPORT).all():
        raise ValueError("Paired terminal outcomes need an exhaustive five-point distribution")
    return frame | {"histogram": hist}


class PairedDistribution(horizon.HorizonPolicy):
    def __init__(self, body):
        super().__init__(body)
        self.distribution = nn.Sequential(nn.Linear(258, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 5))

    def compare(self, obs, moves, margins):
        context = self.body.context(obs)
        joint = self.action_context(context, moves)
        neutral = (joint[:, 1:] + joint[:, :1]) / 2.
        delta = joint[:, 1:] - joint[:, :1]
        hints = margins[:, 1:] - margins[:, :1]
        direct = self.distribution(torch.cat((neutral, delta, hints), dim=-1))
        reverse = self.distribution(torch.cat((neutral, -delta, -hints), dim=-1))
        return (direct + reverse.flip(-1)) / 2.


def load_start(path, allowed, device):
    config = read(path.parent / "config.json")
    if (config.get("architecture") != "entity" or config.get("typing", "legacy") != "legacy"
            or config.get("rosters", "legacy") != "legacy" or config.get("action_indices") != allowed):
        raise ValueError("The warm starts must use the same published entity and action ordering")
    network = PairedDistribution(EntityPolicy(**config["network"]))
    weights = torch.load(path, map_location="cpu", weights_only=True)
    missing, extra = network.load_state_dict(weights, strict=False)
    head = {"distribution." + key for key in network.distribution.state_dict()}
    if set(missing) != head or extra:
        raise ValueError("The HorizonPolicy start does not match the new distribution backbone")
    return network.to(device), config


def comparison_loss(logits, data, support, objective):
    valid = data["valid"][:, 1:]
    target = data["histogram"]
    log_p = logits.float().log_softmax(-1)
    estimate = log_p.exp() @ support
    expected = target @ support
    loss = 4 * (estimate - expected).square()
    if objective == "distribution":
        loss = loss - (target * log_p).sum(-1)
    return loss[valid].mean()


@torch.inference_mode()
def predict(model, obs, actions, margins, batch=96):
    model.eval()
    return torch.cat([model.compare(x, y, z).float().softmax(-1) for x, y, z in zip(
        obs.split(batch), actions.split(batch), margins.split(batch), strict=True)])


def measures(probabilities, data, rows):
    support = torch.tensor(SUPPORT, dtype=torch.float32, device=probabilities.device)
    target = data["histogram"]
    mask = data["valid"][:, 1:]
    mean_value, actual = probabilities @ support, target @ support
    result = {"gap_mae": float((mean_value[mask] - actual[mask]).abs().mean()),
              "zero_gap_mae": float(actual[mask].abs().mean()),
              "distribution_nll": float(-(target[mask] * probabilities[mask].clamp_min(1e-8).log()).sum(-1).mean()),
              "paired_brier": float((probabilities[mask] - target[mask]).square().sum(-1).mean())}
    margins = data["margins"][:, 1:]
    eligible = mask & (margins[..., 0] >= -.20) & (margins[..., 1] >= -.40)
    indices = torch.arange(len(rows), device=probabilities.device)
    for name, values in (("mean", mean_value), ("risk_adjusted", mean_value - .10 * probabilities[..., :2].sum(-1))):
        selected = torch.where(eligible, values, -torch.inf).argmax(-1)
        accept = eligible[indices, selected] & (values[indices, selected] >= .04)
        weighted = torch.where(accept, actual[indices, selected], 0.).cpu().tolist()
        result[name] = {"changed": int(accept.sum()), "effect_by_pool": effects.pool_gain(weighted, rows)[0]}
    return result


def train(model, panels, held_rows, source, trajectory_indices, spec, objective):
    device = panels["train"]["obs"].device
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    sampler = torch.Generator(device=device).manual_seed(spec["seed"])
    support = torch.tensor(SUPPORT, dtype=torch.float32, device=device)
    eligible = torch.as_tensor(trajectory_indices, device=device)
    train, held = panels["train"], panels["held"]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started, training_seconds, curve = perf_counter(), 0., []
    for step in range(1, spec["steps"] + 1):
        model.train()
        pair_indices = torch.randint(len(train["obs"]), (spec["pair_batch"],), device=device, generator=sampler)
        trace_indices = eligible[torch.randint(len(eligible), (spec["trajectory_batch"],), device=device, generator=sampler)]
        target = {key: value[pair_indices] for key, value in train.items()}
        played = {key: source[key][trace_indices] for key in ("obs", "mask", "label", "result")}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            comparison = model.compare(target["obs"], target["actions"], target["margins"])
            policy, value, action_score, _ = model(played["obs"].float(), played["label"][:, None])
        loss = comparison_loss(comparison, target, support, objective)
        win = (played["result"] + 1) / 2
        loss = loss + .25 * F.binary_cross_entropy_with_logits(value.float(), win)
        loss = loss + .25 * F.binary_cross_entropy_with_logits(action_score[:, 0].float(), win)
        loss = loss + .125 * F.cross_entropy(masked(policy.float(), played["mask"]), played["label"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step in spec["evaluation_steps"]:
            torch.cuda.synchronize()
            training_seconds += perf_counter() - started
            prediction = predict(model, held["obs"], held["actions"], held["margins"])
            metrics = measures(prediction, held, held_rows)
            curve.append({"steps": step, "training_seconds": training_seconds, **metrics})
            print(objective, step, round(training_seconds, 2), metrics["gap_mae"],
                  metrics["mean"]["effect_by_pool"], flush=True)
            torch.cuda.synchronize()
            started = perf_counter()
    return {"curve": curve, "training_seconds": training_seconds, "peak_cuda_bytes": torch.cuda.max_memory_allocated()}


def run(args):
    if args.output.exists() or not torch.cuda.is_available():
        raise ValueError("Use a fresh training directory and a CUDA device")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    spec = read(args.design)
    paths = list(map(Path, spec["starting_weights"]))
    if sorted(set(spec["evaluation_steps"])) != spec["evaluation_steps"] or spec["evaluation_steps"][-1] != spec["steps"]:
        raise ValueError("The output weights must be the preregistered final update")
    with patch.object(effects, "frame", paired_frame):
        rows, files, cohorts = effects.load_panels([Path(item) for item in spec["effect_panels"]])
    source = Path(spec["trajectories"])
    initial, trajectory, _, observations, subsets = horizon.load_data(source, "cuda")
    known_pools = set(trajectory["pools"].values())
    for split in ("train", "held"):
        if known_pools.intersection(pool for pool, _, _ in rows[split]):
            raise ValueError("The paired effect and trajectory supervision pools intersect")
    files.update({str(path): digest(path) for path in (Path(__file__), Path(effects.__file__), Path(horizon.__file__),
                 args.design, source / "registration.json", source / "completed.json", *paths,
                 *(path.parent / "config.json" for path in paths))})
    started = perf_counter()
    save(args.output / "registration.json", {"inputs": files, "intermediate": spec["evaluation_steps"],
         "hardware": torch.cuda.get_device_name(), "parameters": {path.parent.name: read(path.parent / "config.json")["total_parameters"]
         for path in paths}, "cohorts": cohorts, "paired_menus": {split: len(items) for split, items in rows.items()},
         "trajectory_rows": len(subsets["full"]), "trajectory_train_pools": initial["train_pools"],
         "api_attempts": 0, "new_pools": 0})
    prepared = {split: effects.table(items, "cuda") for split, items in rows.items()}
    summaries = {}
    for path in paths:
        for objective in OBJECTIVES:
            torch.manual_seed(spec["seed"])
            model, config = load_start(path, trajectory["action_indices"], "cuda")
            name = f"width-{config['network']['width']}-{objective}"
            print(name, flush=True)
            metrics = train(model, prepared, rows["held"], observations, subsets["full"], spec, objective)
            output = args.output / name
            count = sum(parameter.numel() for parameter in model.parameters())
            save(output / "config.json", config | {"distribution_objective": objective, "parameters": count})
            weights = output / "selected.pt"
            torch.save(model.state_dict(), weights)
            summaries[name] = metrics | {"parameters": count, "sha256": digest(weights),
                 "paired_samples": spec["steps"] * spec["pair_batch"],
                 "trajectory_samples": spec["steps"] * spec["trajectory_batch"]}
            save(output / "training.json", summaries[name])
            del model
    if any(digest(Path(path)) != checksum for path, checksum in files.items()):
        raise RuntimeError("A training input changed")
    save(args.output / "report.json", {"models": summaries, "wall_seconds": perf_counter() - started,
         "api_attempts": 0, "scope": "development paired counterfactual outcome distributions"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
