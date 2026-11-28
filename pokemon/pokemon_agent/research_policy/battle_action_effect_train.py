"""Compare absolute, matched-action, and tactical supervision on frozen search menus."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS
from . import battle_action_effect_data, battle_horizon_train
from .battle_action_effect_data import WIDTH
from .battle_horizon_train import HorizonPolicy
from .battle_finalists import SCORE_MARGIN
from .pikapro_entities import EntityPolicy, INPUTS, SLOT_CHOICES
from .terminal_gate_audit import digest


ARMS = {"absolute": (0., 0.), "paired": (8., 0.), "paired-material": (8., 2.)}
THRESHOLD = .04
MIN_SEARCH = -.40


class ActionEffect(HorizonPolicy):
    def __init__(self, body):
        super().__init__(body)
        self.search = nn.Linear(2, 128, bias=False)
        self.material = nn.Linear(128, 1)
        nn.init.zeros_(self.search.weight)
        nn.init.zeros_(self.material.bias)

    def forward(self, obs, moves, margins):
        context = self.body.context(obs)
        joint = self.action_context(context, moves) + self.search(margins)
        terminal = self.body.value(context) + self.residual(joint).squeeze(-1)
        return terminal, self.material(joint).squeeze(-1)


def frame(row, fold, seat):
    actions = row["indices"]
    n = len(actions)
    search = np.asarray(row["search"], dtype=np.float32)
    weight = np.asarray(row["weights"], dtype=np.float32)
    values = np.asarray(row["values"], dtype=np.float32)
    repeats = 2 if fold == "train" else 4
    if (not 2 <= len(set(actions)) == n <= WIDTH or not all(0 <= j < SLOT_CHOICES**2 for j in actions)
            or row["seat"] != seat or len(row["actions"]) != n or len(row["obs"]) != INPUTS
            or not len(weight) or not np.isfinite(weight).all() or not (weight > 0).all()
            or not np.isclose(weight.sum(), 1.) or len(row["groups"]) != len(weight)
            or len(row["worlds"]) not in (1, 2) or len({tuple(draw["seed"]) for draw in row["seeds"]}) != repeats
            or search.ndim != 2 or not search.size or search.shape[1] != n or np.any(search[:, 0] != 0.)
            or not np.isfinite(search).all() or values.shape != (len(weight), repeats, n, 2)
            or not np.isin(values[..., 0], (0., .5, 1.)).all()
            or not np.isfinite(values).all() or np.max(np.abs(values[..., 1])) > 1.):
        raise ValueError("Invalid registered action-effect frame")
    averages = np.einsum("g,gran->ran", weight, values)
    target = averages.mean(0)
    margins = np.stack((search.mean(0), search.min(0)), axis=-1)
    if fold == "held":
        halves = averages[..., 0].reshape(2, 2, n).mean(1).T
    else:
        halves = averages[..., 0].T
    valid = np.arange(WIDTH) < n
    return {
        "obs": np.asarray(row["obs"], dtype=np.float32), "valid": valid,
        "actions": np.pad(actions, (0, WIDTH-n), constant_values=actions[0]),
        "margins": np.pad(margins, ((0, WIDTH-n), (0, 0))),
        "target": np.pad(target, ((0, WIDTH-n), (0, 0))),
        "halves": np.pad(halves, ((0, WIDTH-n), (0, 0))),
    }


def load_panels(paths):
    rows = {"train": [], "held": []}
    files, pools, counts = {}, set(), {}
    opponents = {"train": set(), "held": set()}
    for path in paths:
        reg, report = (path / name for name in ("registration.json", "report.json"))
        initial, done = read(reg), read(report)
        cohort = initial["pools"]
        if (not initial["action_effect"] or initial["api_attempts"] or cohort != done["pools"]
                or cohort.keys() != done["samples"].keys() or not pools.isdisjoint(cohort.values())
                or len(set(cohort.values())) != len(cohort) or done["completed_source_games"] != 2 * len(cohort)):
            raise ValueError("Expected pair-complete, disjoint action-effect collection")
        pools.update(cohort.values())
        split, rival = initial["split"], initial["opponent"]
        opponents[split].add(rival)
        files.update({str(file): digest(file) for file in (reg, report)})
        counts[path.name] = {"pools": len(cohort), "opponent": rival, "fold": split, **done["counts"]}
        for root, checksum in done["samples"].items():
            file = path / "samples" / f"{root}.json"
            if digest(file) != checksum:
                raise ValueError("An archived paired target changed")
            files[str(file)] = checksum
            pair = read(file)
            if set(pair) != set(SEATS):
                raise ValueError("The action-effect panel must have both seats")
            for seat, game in pair.items():
                for sample in game["frames"]:
                    rows[split].append((cohort[root], rival, frame(sample, split, seat)))
    if not all(rows.values()) or opponents["train"] & opponents["held"]:
        raise ValueError("Both splits need examples from independent source policies")
    return rows, files, counts


def table(rows, device):
    return {key: torch.from_numpy(np.stack([frame[key] for _, _, frame in rows])).to(device)
            for key in rows[0][2]}


def centered(value, valid):
    average = (value * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True)
    return value - average


def objective(terminal, material, data, arm):
    paired, tactical = ARMS[arm]
    mask = data["valid"]
    target_terminal = data["target"][..., 0]
    target_material = data["target"][..., 1]
    absolute = F.binary_cross_entropy_with_logits(terminal, target_terminal, reduction="none")
    terminal_error = centered(terminal.sigmoid() - target_terminal, mask)
    material_error = centered(material - target_material, mask)
    return ((absolute + paired * terminal_error.square() + tactical * material_error.square()) * mask).sum() / mask.sum()


def pool_gain(values, rows):
    pools = defaultdict(list)
    for (pool, _, _), value in zip(rows, values, strict=True):
        pools[pool].append(float(value))
    means = {key: mean(values) for key, values in pools.items()}
    return {"mean": mean(means.values()), "ci95": mean_ci(list(means.values())), "pools": len(means)}, means


def evaluate(predicted, data, rows):
    predicted = predicted.cpu().numpy()
    valid = data["valid"].cpu().numpy()
    actual = data["target"][..., 0].cpu().numpy()
    halves = data["halves"].cpu().numpy()
    search = data["margins"].cpu().numpy()
    feasible = valid & (search[..., 0] >= -SCORE_MARGIN) & (search[..., 1] >= MIN_SEARCH)
    targets = actual - actual[:, :1]
    estimates = predicted - predicted[:, :1]
    active = valid.copy()
    active[:, 0] = False
    keys = np.arange(len(rows))
    ranked = np.where(feasible, estimates, -np.inf).argmax(1)
    chosen = np.where(estimates[keys, ranked] >= THRESHOLD, ranked, 0)
    estimates = {"changes": int(np.count_nonzero(chosen)),
                 "value_rmse": float(np.sqrt(np.mean((actual[valid] - predicted[valid]) ** 2))),
                 "gap_mae": float(np.abs((estimates - targets)[active]).mean()),
                 "zero_gap_mae": float(np.abs(targets[active]).mean()),
                 "simulated_gain": pool_gain(targets[keys, chosen], rows)[0]}
    margins = halves - halves[:, :1]
    estimates["independent_halves"] = [pool_gain(margins[keys, chosen, index], rows)[0] for index in (0, 1)]
    rivals = [rival for _, rival, _ in rows]
    estimates["by_rival"] = by_rival = {}
    for name in sorted(set(rivals)):
        subset = np.asarray([name == rival for rival in rivals])
        by_rival[name] = pool_gain(targets[keys, chosen][subset], [row for row in rows if row[1] == name])[0]
    estimates["gains_by_pool"] = pool_gain(targets[keys, chosen], rows)[1]
    return estimates


@torch.inference_mode()
def predict(model, data):
    model.eval()
    arguments = [data[name].split(96) for name in ("obs", "actions", "margins")]
    return torch.cat([model(*batch)[0].sigmoid() for batch in zip(*arguments, strict=True)])


def optimize(model, datasets, held_rows, args, arm):
    device = datasets["train"]["obs"].device
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=.01, fused=True)
    random = torch.Generator(device=device).manual_seed(args.seed)
    train, held = datasets["train"], datasets["held"]
    steps, count = args.updates, len(train["obs"])
    curve = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started, elapsed = perf_counter(), 0.
    for step in range(1, steps + 1):
        model.train()
        sample = torch.randint(count, (args.batch,), device=device, generator=random)
        data = {key: value[sample] for key, value in train.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            terminal, material = model(data["obs"], data["actions"], data["margins"])
            loss = objective(terminal.float(), material.float(), data, arm)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % args.interval == 0 or step == steps:
            torch.cuda.synchronize()
            elapsed += perf_counter() - started
            measured = evaluate(predict(model, held), held, held_rows)
            curve.append({"update": step, "seconds": elapsed, **measured})
            print(arm, step, round(elapsed, 2), measured["changes"], measured["simulated_gain"], flush=True)
            started = perf_counter()
    return {"curve": curve, "update_seconds": elapsed, "draws": count, "sampled_frames": steps * args.batch,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated()}


def load(checkpoint, device, *, horizon=False):
    config = read(checkpoint.parent / "config.json")
    if config["architecture"] != "entity" or len(config["action_indices"]) != 1089:
        raise ValueError("This experiment requires the dense course joint action representation")
    body = EntityPolicy(**config["network"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ActionEffect(body)
    missing, extra = model.load_state_dict(state, strict=not horizon)
    if horizon and (set(missing) != {"search.weight", "material.weight", "material.bias"} or extra):
        raise ValueError("The prepared HorizonPolicy checkpoint and its public inputs differ")
    return model.to(device), config


def run(args):
    if args.output.exists() or min(args.updates, args.batch, args.interval) <= 0:
        raise ValueError("Use a fresh training directory and positive optimization budgets")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    rows, files, counts = load_panels(args.panel)
    paths = [Path(__file__), Path(battle_action_effect_data.__file__), Path(battle_horizon_train.__file__),
             *args.start, *(path.parent / "config.json" for path in args.start)]
    files.update({str(path): digest(path) for path in paths})
    plan = {"inputs": files, "arms": ARMS, "threshold": THRESHOLD, "updates": args.updates, "batch": args.batch,
            "seed": args.seed, "fold_sizes": {key: len(value) for key, value in rows.items()},
            "scope": "counterfactual simulator continuation on separate development pools", "api_attempts": 0}
    save(args.output / "registration.json", plan)
    datasets = {key: table(value, "cuda") for key, value in rows.items()}
    report, allowed = {}, None
    for checkpoint in args.start:
        for arm in ARMS:
            torch.manual_seed(args.seed)
            model, config = load(checkpoint, "cuda", horizon=True)
            if allowed is not None and allowed != config["action_indices"]:
                raise ValueError("Starting checkpoints disagree on legal action mapping")
            allowed = config["action_indices"]
            width = config["network"]["width"]
            name = f"w{width}-{arm}"
            if name in report:
                raise ValueError("Use distinct starting widths")
            print(name, flush=True)
            stats = optimize(model, datasets, rows["held"], args, arm)
            out = args.output / name
            save(out / "config.json", config | {"effect_arm": arm, "threshold": THRESHOLD,
                 "parameters": sum(p.numel() for p in model.parameters())})
            weights = out / "selected.pt"
            torch.save(model.state_dict(), weights)
            report[name] = stats | {"sha256": digest(weights), "parent_sha256": files[str(checkpoint)]}
            save(out / "training.json", report[name])
            del model
    if any(digest(Path(path)) != checksum for path, checksum in files.items()):
        raise RuntimeError("A registered action-effect training input changed")
    save(args.output / "report.json", {"arms": report, "cohorts": counts, "scope": plan["scope"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--start", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name, initial in (("updates", 800), ("batch", 64), ("interval", 400), ("seed", 20617)):
        parser.add_argument(f"--{name}", type=int, default=initial)
    run(parser.parse_args())
