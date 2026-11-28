"""Fit a decision gate and audit it on independent public action-quality replays."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from .battle_opportunity import fit_ridge, predict
from .terminal_gate_audit import digest


def load_fold(folder, design, fold):
    registered, completed = (folder / name for name in ("registration.json", "completed.json"))
    reg, report = read(registered), read(completed)
    pools = {int(root): value for root, value in reg["pools"].items()}
    if (reg["fold"] != fold or report["pools"] != reg["pools"] or reg["api_attempts"] or report["api_attempts"]
            or len(set(pools.values())) != len(pools) or report["counts"]["games_replayed"] != 4 * len(pools)
            or reg["inputs"].get(str(design)) != digest(design)):
        raise ValueError("The leverage replays differ from the study registration")
    paths = {str(path): digest(path) for path in (registered, completed)}
    rows = []
    for file, facts in report["batches"].items():
        path = folder / file
        checksum = digest(path)
        if checksum != facts["sha256"]:
            raise ValueError("A decision sample changed")
        paths[str(path)] = checksum
        sample = read(path)
        if len(sample) != facts["rows"]:
            raise ValueError("A terminal data batch is incomplete")
        rows.extend(sample)
    recorded = Counter(row["root"] for row in rows)
    if (len(rows) != report["counts"]["labelled_windows"] or not set(recorded).issubset(pools)
            or max(recorded.values(), default=0) > 4):
        raise ValueError("A labelled change exceeds its registered source games")
    for row in rows:
        weight = np.asarray(row["weights"])
        if (len(weight) != len(row["draws"]) or not np.isclose(weight.sum(), 1.)
                or len(row["feature"]) != 10 or not np.all(np.isfinite(row["feature"]))
                or not np.isclose((weight * row["draws"]).sum(), row["terminal_mean"])):
            raise ValueError("A paired outcome cannot be reproduced from its stored branches")
    return rows, pools, paths, report


def training(rows, config):
    if len(rows) < 2:
        raise ValueError("The training set needs distinct action disagreements")
    counts = Counter(row["root"] for row in rows)
    features = np.asarray([row["feature"] for row in rows])
    y = np.asarray([row["terminal_mean"] for row in rows])
    weights = np.asarray([1 / counts[row["root"]] for row in rows])
    model = fit_ridge(features, y, weights, config["ridge"])
    scores = predict(model, features)
    margin = features[:, 1] - features[:, 0]
    quantile = 1 - config["fraction"]
    cuts = {"model": max(0., float(np.quantile(scores, quantile))),
            "margin": float(np.quantile(margin, quantile))}
    return model, cuts, {"labelled_windows": len(rows), "positive": int((y > 0).sum()),
                         "negative": int((y < 0).sum()), "pools": len(counts)}


def cohort_pools(design_path, design, pool_values):
    owners = {}
    for cohort in design["held"]:
        reg = read(design_path.parent / cohort["cohort"] / "registration.json")
        for root, card_hash in reg["pools"].items():
            root = int(root)
            if card_hash != pool_values[root] or root in owners or reg["opponent"] != cohort["opponent"]:
                raise ValueError("The independent source pools do not match the labelled holdout")
            owners[root] = reg["opponent"]
    if owners.keys() != pool_values.keys():
        raise ValueError("The holdout failed to fill all registered task blocks")
    return owners


def summarize(rows, choices, owners):
    selected = [(row["root"], row["terminal_mean"]) for row, take in zip(rows, choices, strict=True) if take]
    estimates = {pool: 0. for pool in owners}
    for pool, value in selected:
        estimates[pool] += value / 4.
    cohorts = {}
    for name in ["all", *sorted(set(owners.values()))]:
        subset = [value for pool, value in estimates.items() if name == "all" or owners[pool] == name]
        accepted = [value for pool, value in selected if name == "all" or owners[pool] == name]
        cohorts[name] = {"pools": len(subset), "source_games": 4 * len(subset), "accepted_labelled": len(accepted),
                         "positive": sum(value > 0 for value in accepted), "negative": sum(value < 0 for value in accepted),
                         "gain": mean(subset), "ci95": mean_ci(subset),
                         "conditional_gain": mean(accepted) if accepted else None}
    return cohorts


def run(args):
    if args.output.exists():
        raise ValueError("Use a fresh decision gate fit directory")
    design = read(args.design)
    train, train_pools, train_inputs, train_count = load_fold(args.train, args.design, "train")
    start = perf_counter()
    config = design["selective"]
    model, cuts, fitted = training(train, config)
    save(args.output / "selection.json", {"head": model, "thresholds": cuts, "fit": fitted,
         "design_sha256": digest(args.design), "inputs": train_inputs, "wall_seconds": perf_counter() - start})
    checksum = digest(args.output / "selection.json")
    held, held_pools, held_inputs, held_count = load_fold(args.held, args.design, "held")
    if not set(train_pools.values()).isdisjoint(held_pools.values()) or not {
            row["rival"] for row in train}.isdisjoint(row["rival"] for row in held):
        raise ValueError("Training and held labels overlap")
    owners = cohort_pools(args.design, design, held_pools)
    features = np.asarray([row["feature"] for row in held], dtype=float).reshape(-1, 10)
    learned_score = predict(model, features)
    margins = features[:, 1] - features[:, 0]
    flags = {"original": np.zeros(len(held), dtype=bool), "uncalibrated": np.ones(len(held), dtype=bool),
             "margin_gate": margins > cuts["margin"], "learned_gate": learned_score > cuts["model"]}
    arms = {name: summarize(held, flag, owners) for name, flag in flags.items()}
    chosen = arms["learned_gate"]["all"]
    gain = chosen["gain"]
    conditions = {"support": chosen["accepted_labelled"] >= config["minimum_admissions"],
                  "return": gain >= config["minimum_gain"],
                  "ci": chosen["ci95"][0] > 0.,
                  "transfer": min(row["gain"] for name, row in arms["learned_gate"].items() if name != "all") >= 0.}
    if digest(args.output / "selection.json") != checksum or any(digest(Path(path)) != sha for path, sha in held_inputs.items()):
        raise RuntimeError("A fit or holdout input changed")
    save(args.output / "report.json", {"design_sha256": digest(args.design), "selection_sha256": checksum,
         "held_inputs": held_inputs, "labels_train": train_count, "labels_held": held_count,
         "held_effects": arms, "disagreements_without_labels": held_count["counts"]["disagreeing_windows"] - len(held),
         "missing_label_upper_absolute_effect": (
             held_count["counts"]["disagreeing_windows"] - len(held)) / (4 * len(held_pools)),
         "scope": "paired simulated continuation scores after forcing the recorded reply in public worlds",
         "qualifies": all(conditions.values()), "gate": conditions, "new_acceptance_pools": 0, "api_attempts": 0})
    print({name: group["all"] for name, group in arms.items()}, conditions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "train", "held", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
