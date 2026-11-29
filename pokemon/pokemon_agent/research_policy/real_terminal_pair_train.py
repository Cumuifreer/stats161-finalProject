"""Calibrate the crossed Battle model against matched, executed outcomes."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..draft_league import read, save
from . import battle_horizon_train as horizon
from .crossed_terminal_train import CrossedDistribution, THRESHOLD
from .paired_terminal_distribution import EntityPolicy, SUPPORT, predict
from .pikapro_selfplay import masked
from .terminal_gate_audit import digest


ARMS = ("distill", "real")


def batch(rows, device):
    obs, actions, margins, valid, sampled, gaps, propensity = [], [], [], [], [], [], []
    for row in rows:
        menu = row["menu"]
        ids = menu["indices"]
        search = np.asarray(menu["search"], dtype=np.float32)
        keep = len(ids)
        obs.append(row["obs"])
        actions.append(np.pad(ids, (0, 3-keep), constant_values=ids[0]))
        margin = np.stack((search.mean(0), search.min(0)), axis=-1)
        margins.append(np.pad(margin, ((0, 3-keep), (0, 0))))
        valid.append(np.arange(2) < keep-1)
        sampled.append(row["rank"]-1)
        gaps.append(SUPPORT.index(row["gap"]))
        propensity.append(row["propensity"])
    arrays = (np.asarray(obs, dtype=np.float32), np.asarray(actions, dtype=np.int64), np.asarray(margins),
              np.asarray(valid), np.asarray(sampled, dtype=np.int64), np.asarray(gaps, dtype=np.int64),
              np.asarray(propensity, dtype=np.float32))
    return {key: torch.from_numpy(values).to(device) for key, values in zip(
        ("obs", "actions", "margins", "valid", "sampled", "gap_index", "propensity"), arrays, strict=True)}


def policy_effect(probabilities, panel, rows, pools, support):
    values = (probabilities @ support).min(-1).values
    best, choice = torch.where(panel["valid"], values, -torch.inf).max(1)
    proposes = best >= THRESHOLD
    supported = proposes & (choice == panel["sampled"])
    observed = support[panel["gap_index"]]
    estimates = torch.where(supported, observed/panel["propensity"], 0.).cpu().tolist()
    score_by_pool = dict.fromkeys(pools, 0.)
    for row, score in zip(rows, estimates, strict=True):
        score_by_pool[row["pool"]] += score/2
    mixture = probabilities[torch.arange(len(rows), device=choice.device), panel["sampled"]].mean(1)
    sampled_mean = mixture @ support
    return score_by_pool, {
        "full_menu_nominations": int(proposes.sum()),
        "logged_nominations": int(supported.sum()),
        "sampled_pair_mse": float((sampled_mean - observed).square().mean()),
        "sampled_pair_nll": float(-mixture.gather(1, panel["gap_index"][:, None]).clamp_min(1e-8).log().mean()),
    }


def by_pool(effects, groups, rng):
    arrays = {name: np.asarray([effects[pool] for pool in pools]) for name, pools in groups.items()}
    summary = {}
    for name, values in arrays.items():
        draws = values[rng.integers(0, len(values), (16000, len(values)))].mean(1)
        summary[name] = {"ipw_win_difference": float(values.mean()), "pools": len(values),
                         "pool_ci95": np.quantile(draws, [.025, .975]).tolist()}
    n = sum(len(values) for values in arrays.values())
    draws = sum(values[rng.integers(0, len(values), (16000, len(values)))].sum(1)
                for values in arrays.values()) / n
    return {"all": {"ipw_win_difference": sum(values.sum() for values in arrays.values()) / n,
                    "pools": n, "pool_ci95": np.quantile(draws, [.025, .975]).tolist()}, **summary}


def from_start(path, allowed):
    config = read(path.parent / "config.json")
    if config["action_indices"] != allowed or config.get("crossed_style_objective") != "crossed":
        raise ValueError("A registered prior must use the same local joint action vocabulary")
    model = CrossedDistribution(EntityPolicy(**config["network"]))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.cuda(), config


def update(model, table, reference, trajectory, trajectory_ids, spec, weight, report):
    device = table["obs"].device
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=.01, fused=True)
    sampler = torch.Generator(device=device).manual_seed(spec["seed"])
    ids = torch.as_tensor(trajectory_ids, device=device)
    pair_positions = torch.arange(spec["batch"], device=device)
    total, curve = 0., []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = perf_counter()
    for step in range(1, spec["steps"] + 1):
        model.train()
        sample = torch.randint(len(reference), (spec["batch"],), device=device, generator=sampler)
        anchors = ids[torch.randint(len(ids), (spec["anchor_batch"],), device=device, generator=sampler)]
        data = {name: values[sample] for name, values in table.items() if name != "propensity"}
        target = reference[sample]
        sampled = data["sampled"]
        hard = F.one_hot(data["gap_index"], num_classes=len(SUPPORT)).float()[:, None]
        target[pair_positions, sampled] = target[pair_positions, sampled].lerp(hard, weight)
        actual = {name: trajectory[name][anchors] for name in ("obs", "mask", "label", "result")}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.compare(data["obs"], data["actions"], data["margins"])
            policy, value, action_value, _ = model(actual["obs"].float(), actual["label"][:, None])
        loss = -(target * logits.float().log_softmax(-1)).sum(-1)[data["valid"]].mean()
        win = (actual["result"] + 1.) / 2.
        loss = loss + .25 * F.binary_cross_entropy_with_logits(value.float(), win)
        loss = loss + .25 * F.binary_cross_entropy_with_logits(action_value[:, 0].float(), win)
        loss = loss + .125 * F.cross_entropy(masked(policy.float(), actual["mask"]), actual["label"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step in spec["evaluation_steps"]:
            torch.cuda.synchronize()
            total += perf_counter() - started
            scores, summary = report(model)
            curve.append({"step": step, "optimizer_seconds": total, **summary})
            print(step, round(total, 2), summary["sampled_pair_nll"], summary["result"]["all"], flush=True)
            torch.cuda.synchronize()
            started = perf_counter()
    return scores, {"curve": curve, "optimizer_seconds": total, "peak_cuda_bytes": torch.cuda.max_memory_allocated()}


def run(args):
    if args.output.exists() or not torch.cuda.is_available():
        raise ValueError("Fit via CUDA into a fresh output")
    started = perf_counter()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    design, spec, audit, labels = map(read, (args.design, args.fit_design, args.audit, args.labels))
    if (spec["data_design_sha256"] != digest(args.design) or labels["design_sha256"] != digest(args.design)
            or audit["labels_sha256"] != digest(args.labels) or spec["arms"] != list(ARMS)
            or not 0 < spec["real_weight"] < 1. or spec["evaluation_steps"][-1] != spec["steps"]
            or any(record["api_attempts"] for record in (design, spec, audit))
            or audit["final_blind_matches"] or labels["rows"]["smoke"]):
        raise ValueError("The fit requires completed, preregistered, disjoint development folds")
    rows = labels["rows"]
    pools = labels["pools"]
    if (not all(rows[split] for split in ("train", "held")) or set(pools["train"]) & set(pools["held"])
            or any(row["pool"] not in pools[split] for split in ("train","held") for row in rows[split])
            or any(digest(Path(p)) != h for p, h in audit["inputs"].items())):
        raise ValueError("Training and held pool provenance must remain intact")
    held_groups = defaultdict(list)
    for group, sha in audit["pools"].items():
        panel = design["groups"][group.split("/")[0]]
        if panel["fold"] == "held":
            held_groups[panel["opponent"]].append(sha)
    if set(pools["held"]) != {sha for values in held_groups.values() for sha in values}:
        raise ValueError("Held comparison omitted a registered pool")
    trajectory_path = Path(spec["auxiliary"])
    auxiliary, trajectory_signature, _, trajectory, subsets = horizon.load_data(trajectory_path, "cuda")
    if set(trajectory_signature["pools"].values()).intersection(pools["train"] + pools["held"]):
        raise ValueError("An auxiliary trajectory reuses a development label pool")
    config_files = [Path(name).parent / "config.json" for name in spec["models"]]
    input_files = [args.design, args.fit_design, args.audit, args.labels, Path(__file__), *config_files,
                   trajectory_path / "registration.json", trajectory_path / "completed.json"]
    inputs = {path.as_posix(): digest(path) for path in input_files}
    if any(digest(Path(path)) != sha for path, sha in spec["models"].items()):
        raise ValueError("The locked start weights changed")
    save(args.output / "registration.json", {"inputs": inputs | spec["models"], "labels": audit["labels"],
         "held_groups": dict(held_groups), "auxiliary_sources": auxiliary["families"],
         "hardware": torch.cuda.get_device_name(), "api_attempts": 0, "final_blind_matches": 0})
    tables = {split: batch(rows[split], "cuda") for split in ("train", "held")}
    support = torch.as_tensor(SUPPORT, device="cuda")

    def held_report(model):
        data = tables["held"]
        prob = predict(model, *(data[key] for key in ("obs", "actions", "margins")))
        effects, stats = policy_effect(prob, data, rows["held"], pools["held"], support)
        return effects, stats | {"result": by_pool(effects, held_groups, np.random.default_rng(60070))}

    reports = {}
    for registered in spec["models"]:
        checkpoint = Path(registered)
        model, config = from_start(checkpoint, trajectory_signature["action_indices"])
        width = str(config["network"]["width"])
        table = tables["train"]
        reference = predict(model, *(table[name] for name in ("obs", "actions", "margins"))).clone()
        _, prior = held_report(model)
        del model
        scores, variants = {}, {}
        for arm in ARMS:
            torch.manual_seed(spec["seed"])
            model, config = from_start(checkpoint, trajectory_signature["action_indices"])
            strength = spec["real_weight"] if arm == "real" else 0.
            scores[arm], history = update(model, table, reference, trajectory, subsets["full"], spec, strength, held_report)
            folder = args.output / f"width-{width}-{arm}"
            count = sum(p.numel() for p in model.parameters())
            save(folder / "config.json", config | {"parameters": count, "actual_terminal_weight": strength})
            torch.save(model.state_dict(), folder / "selected.pt")
            variants[arm] = history | {"sha256": digest(folder/"selected.pt"), "parameters": count,
                                      "pair_samples": spec["steps"] * spec["batch"],
                                      "trajectory_samples": spec["steps"] * spec["anchor_batch"]}
            save(folder / "training.json", variants[arm])
            del model
        contrast = by_pool({p: scores["real"][p] - scores["distill"][p] for p in pools["held"]},
                           held_groups, np.random.default_rng(60071))
        real = variants["real"]["curve"][-1]
        gate = spec["model_gate"]
        checks = {"logged_nominations": real["logged_nominations"] >= gate["min_nominations"],
                  "above_no_change": real["result"]["all"]["pool_ci95"][0] > gate["lower_ci_over_no_change"],
                  "above_distill": contrast["all"]["pool_ci95"][0] > gate["lower_ci_over_distill"]}
        reports[width] = {"prior": prior, "models": variants, "real_minus_distill": contrast,
                          "gate": checks, "eligible_for_full_matches": all(checks.values())}
    if any(digest(Path(path)) != sha for path, sha in (inputs | spec["models"]).items()):
        raise RuntimeError("A registered training input changed")
    save(args.output / "report.json", {"widths": reports, "api_attempts": 0, "final_blind_matches": 0,
         "wall_seconds": perf_counter()-started, "scope": "offline causal estimates under sampled logged choices"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "fit-design", "audit", "labels", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
