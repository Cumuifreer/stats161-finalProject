"""Test whether trajectory-trained values rank independently simulated choices."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS
from . import battle_horizon_train, pikapro_entities
from .battle_finalist_probe_audit import validate
from .terminal_gate_audit import digest


MARGIN = .04


def panel(paths, excluded):
    rows = []
    files = []
    seen = set(excluded)
    for path in paths:
        references = [path / name for name in ("registration.json", "report.json")]
        registration, report = map(read, references)
        files.extend(references)
        pools = registration["pools"]
        if (pools != report["pools"] or not registration["paired_probe"] or not seen.isdisjoint(pools.values())
                or pools.keys() != report["samples"].keys() or report["completed_source_games"] != 2 * len(pools)
                or len(set(pools.values())) != len(pools)):
            raise ValueError("Paired simulator panels must be complete and independent of trajectory training")
        seen.update(pools.values())
        for root, checksum in report["samples"].items():
            file = path / "samples" / f"{root}.json"
            if digest(file) != checksum:
                raise ValueError("A simulator label differs from its registered content")
            files.append(file)
            game = read(file)
            if set(game) != set(SEATS):
                raise ValueError("Simulated positions must cover both seats")
            for record in game.values():
                for frame in record["frames"]:
                    effects, weights, _, _ = validate(frame)
                    if len(frame["indices"]) != 2 or not all(0 <= j < pikapro_entities.SLOT_CHOICES**2
                                                              for j in frame["indices"]):
                        raise ValueError("The simulator panel needs two course Battle moves")
                    observed = weights @ effects
                    rows.append({"pool": pools[root], "opponent": registration["opponent"], "obs": frame["obs"],
                                 "actions": frame["indices"], "draws": observed.tolist()})
    return rows, files


def load(path, allowed, device):
    config = read(path.parent / "config.json")
    if (config["action_indices"] != allowed or config.get("architecture") != "entity"
            or config.get("rosters", "legacy") != "legacy" or config.get("typing", "legacy") != "legacy"):
        raise ValueError("The checkpoint must encode the same course Battle observation and actions")
    body = pikapro_entities.EntityPolicy(**config["network"])
    model = battle_horizon_train.HorizonPolicy(body)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def group(values, rows):
    pools = defaultdict(list)
    for value, row in zip(values, rows, strict=True):
        pools[row["pool"]].append(float(value))
    return {pool: float(np.mean(y)) for pool, y in pools.items()}


def effect(values, rows):
    means = list(group(values, rows).values())
    return {"pools": len(means), "mean": float(np.mean(means)), "ci95": mean_ci(means)}


def report_scores(delta, draws, rows):
    actual = draws.mean(1)
    chosen = delta >= MARGIN
    labels = {
        "gap_mean": float(delta.mean()), "gap_mae": float(np.abs(delta - actual).mean()),
        "zero_gap_mae": float(np.abs(actual).mean()), "changes": int(chosen.sum()),
        "observations": len(rows), "simulated_effect": effect(chosen * actual, rows),
        "first_three_draws": effect(chosen * draws[:, :3].mean(1), rows),
        "last_three_draws": effect(chosen * draws[:, 3:].mean(1), rows),
    }
    return labels


@torch.inference_mode()
def score(model, observations, actions):
    predictions = [model.probabilities(obs, opts) for obs, opts in
                   zip(observations.split(128), actions.split(128), strict=True)]
    values = torch.cat(predictions).cpu().numpy()
    return values[:, 1] - values[:, 0]


@torch.inference_mode()
def latency(model, observations, actions, device):
    model.to(device)
    observations = observations[:128].to(device)
    actions = actions[:128].to(device)
    synchronize = {"cpu": lambda: None, "cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}[device]
    model.probabilities(observations[:1], actions[:1])
    synchronize()
    elapsed = []
    for i in range(len(observations)):
        start = perf_counter()
        model.probabilities(observations[i:i+1], actions[i:i+1])
        synchronize()
        elapsed.append((perf_counter() - start) * 1000.)
    return {"requests": len(elapsed), "median_ms": float(np.median(elapsed)), "p95_ms": float(np.quantile(elapsed, .95)),
            "model_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters())}


def run(args):
    if args.output.exists():
        raise ValueError("Use a fresh simulator-transfer report")
    torch.set_num_threads(1)
    data = args.data / "registration.json"
    corpus = read(data)
    action_manifest = args.data / "completed.json"
    allowed = read(action_manifest)["action_indices"]
    rows, inputs = panel(args.panel, corpus["pools"].values())
    weights, cohort_names, common = [], set(), None
    for folder in args.fit:
        fit_reg, fit_report = folder / "registration.json", folder / "report.json"
        registration = read(fit_reg)
        if not fit_report.exists():
            fit_report = folder / "partial.json"
        training = read(fit_report)
        settings = {key: registration[key] for key in ("seed", "updates", "batch", "lr", "arms")}
        inputs_by_path = {path.replace("\\", "/"): checksum for path, checksum in registration["inputs"].items()}
        if ((common is not None and common != settings)
                or inputs_by_path.get(data.as_posix()) != digest(data)):
            raise ValueError("The training and transfer corpus or optimization identity differs")
        common = settings
        inputs.extend((fit_reg, fit_report))
        for cohort, entries in training.get("arms", training).items():
            if cohort in cohort_names:
                raise ValueError("Select one source for each training cohort")
            cohort_names.add(cohort)
            for arm in settings["arms"]:
                path = folder / f"{cohort}-{arm}" / "selected.pt"
                if digest(path) != entries[arm]["checkpoint_sha256"]:
                    raise ValueError("A trained weight changed before transfer")
                weights.append(path)
    if not rows or not weights:
        raise ValueError("The registered transfer needs trained candidates and paired simulator positions")
    paths = [Path(__file__), Path(battle_horizon_train.__file__), data, action_manifest,
             *inputs, *weights, *(weight.parent / "config.json" for weight in weights)]
    lock = {str(path): digest(path) for path in paths}
    save(args.output / "registration.json", {"sources": lock, "threshold": MARGIN,
         "selection": "fixed before training, Q advantage alternative over anchor",
         "device": args.device, "acceptance": False})
    observations = torch.tensor([row["obs"] for row in rows], dtype=torch.float32, device=args.device)
    actions = torch.tensor([row["actions"] for row in rows], dtype=torch.long, device=args.device)
    draws = np.asarray([row["draws"] for row in rows])
    groups = {"all": np.ones(len(rows), dtype=bool)}
    opponents = np.asarray([row["opponent"] for row in rows])
    for name in sorted(set(opponents)):
        groups[name] = opponents == name
    predictions = {}
    report = {}
    for path in weights:
        model = load(path, allowed, args.device)
        delta = score(model, observations, actions)
        if not np.isfinite(delta).all():
            raise ValueError("Transfer scored a non-finite candidate")
        name = path.parent.name
        predictions[name] = delta
        report[name] = {name: report_scores(delta[sel], draws[sel], [row for row, pick in zip(rows, sel, strict=True) if pick])
                        for name, sel in groups.items()}
        if args.device != "cpu":
            report[name][args.device] = latency(model, observations, actions, args.device)
        report[name]["cpu"] = latency(model, observations, actions, "cpu")
        print(name, report[name]["all"], report[name]["cpu"], flush=True)
        del model
    delta_report = {}
    for name, delta in predictions.items():
        if name.endswith("-tactics"):
            ref = predictions[name.removesuffix("-tactics") + "-outcome"]
            diff = (np.asarray(delta >= MARGIN, dtype=int) - (ref >= MARGIN)) * draws.mean(1)
            delta_report[name] = {
                group: effect(diff[sel], [row for row, pick in zip(rows, sel, strict=True) if pick])
                for group, sel in groups.items()}
    if any(digest(Path(path)) != expected for path, expected in lock.items()):
        raise RuntimeError("A locked paired transfer input changed")
    evidence = [{key: row[key] for key in ("pool", "opponent", "actions", "draws")} for row in rows]
    save(args.output / "paired-values.json", {"rows": evidence, "predictions": {k: v.tolist() for k, v in predictions.items()}})
    save(args.output / "report.json", {"scope": "independent simulator labels, no complete-game gains", "threshold": MARGIN,
        "models": report, "tactics_vs_outcome": delta_report, "api_cost_usd": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fit", type=Path, action="append", required=True)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda", "mps"))
    run(parser.parse_args())
