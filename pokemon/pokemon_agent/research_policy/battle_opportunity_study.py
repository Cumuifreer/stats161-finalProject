"""Fit early finalist scores on development pools and audit separate terminal draws."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np
import torch

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS
from .battle_action_effect_review import EffectReview
from .battle_opportunity import OpportunityReview, fit_ridge, predict, stable_targets, with_model
from .battle_precision_audit import unpack
from .terminal_gate_audit import digest


def load_fold(design, directory, fold, seen):
    frames, inputs, coverage, owners = [], {}, {}, {}
    paths = [(directory / part["dir"], part) for part in design["source_cohorts"] if part["fold"] == fold]
    if fold == "train":
        paths.extend((directory / name, None) for name in design["legacy_train"])
    for path, spec in paths:
        reg_path, report_path = path / "registration.json", path / "report.json"
        reg, report = read(reg_path), read(report_path)
        pools, samples = reg["pools"], report["samples"]
        terminal_only = reg.get("precision_terminal_only", False)
        if (reg["split"] != fold or not reg["precision"] or terminal_only != (spec is not None)
                or reg["api_attempts"] != 0 or report.get("api_attempts") != 0
                or any(key not in pools for key in samples) or len(samples) != len(pools)
                or report["pools"] != pools or report["completed_source_games"] != 2 * len(pools)
                or not seen.isdisjoint(pools.values()) or len(set(pools.values())) != len(pools)):
            raise ValueError(f"Incomplete or overlapping paired samples in {path}")
        if spec and set(pools) != {str(root) for root in range(spec["seed"], spec["seed"] + spec["pools"])}:
            raise ValueError(f"Unexpected source seeds in {path}")
        seen.update(pools.values())
        rival = reg["opponent"]
        inputs.update({str(file): digest(file) for file in (reg_path, report_path)})
        n_frames = len(frames)
        wins = []
        for root, checksum in samples.items():
            file = path / "samples" / f"{root}.json"
            if digest(file) != checksum:
                raise ValueError(f"Changed paired sample in {path}")
            inputs[str(file)] = checksum
            pool = pools[root]
            owners[pool] = rival
            match = read(file)
            if set(match) != set(SEATS):
                raise ValueError("The source games must include both seat assignments")
            wins.append(sum(game["winner"] == seat for seat, game in match.items()) / 2)
            for seat, game in match.items():
                turns = [row["turn"] for row in game["frames"]]
                if len(turns) != len(set(turns)) or not set(turns).issubset(design["turns"]):
                    raise ValueError("Unexpected early turn in a source game")
                for row in game["frames"]:
                    weights, terminal, _, _ = unpack(row, fold, seat, terminal_only=terminal_only)
                    draws = np.einsum("g,gda->da", weights, terminal)
                    frames.append((pool, row, draws))
        coverage[path.name] = {"fold": fold, "rival": rival, "source_games": 2 * len(pools),
                               "frozen_source_wins": int(2 * sum(wins)), "frozen_source_ci95": mean_ci(wins),
                               "frames": len(frames) - n_frames, "wall_seconds": report["wall_seconds"],
                               **report["counts"]}
    if not frames:
        raise ValueError(f"No usable {fold} positions")
    return frames, owners, inputs, coverage


def score_row(review, row):
    obs = np.asarray(row["obs"], dtype=np.float32)
    scores = np.asarray(row["search"], dtype=float)
    return with_model(review, obs, row["indices"], scores)


def fit(design, review, frames):
    features, means, stable, pools = [], [], [], []
    for pool, row, draws in frames:
        values, _ = score_row(review, row)
        average, reliable = stable_targets(draws, design["stable_label"]["minimum_absolute_mean"])
        features.extend(values)
        means.extend(average)
        stable.extend(reliable)
        pools.extend([pool] * len(values))
    counts = Counter(pools)
    weights = np.asarray([1 / counts[pool] for pool in pools])
    x = np.asarray(features)
    reliability = np.asarray(stable)
    heads = {}
    for name, columns, targets in (("mean_with_model", x, means), ("stable_with_model", x, stable),
                                    ("stable_search", x[:, :-1], stable)):
        heads[name] = fit_ridge(columns, np.asarray(targets), weights, design["ridge"])
    return heads, {"examples": len(x), "featured_pools": len(counts), "positive": int(sum(reliability > 0)),
                   "negative": int(sum(reliability < 0)), "ambiguous": int(sum(reliability == 0))}


def estimate(rows, pools):
    gains = defaultdict(list)
    changes, improvements, harms = 0, 0, 0
    for pool, changed, gain, _ in rows:
        gains[pool].append(gain)
        changes += changed
        improvements += gain > 0
        harms += gain < 0
    values = [mean(gains[pool]) if pool in gains else 0. for pool in pools]
    return {"pools": len(values), "frames": len(rows), "changes": int(changes),
            "improved_frames": int(improvements), "harmed_frames": int(harms),
            "gain": mean(values), "ci95": mean_ci(values)}


def evaluate(design, review, live, heads, frames, owners):
    parts, prediction_error, details, timings = defaultdict(list), defaultdict(list), [], []
    first, last = design["eval_reference"]
    for pool, row, draws in frames:
        features, raw = score_row(review, row)
        _, reliable = stable_targets(draws, design["stable_label"]["minimum_absolute_mean"])
        reference = draws[first:last].mean(0)
        obs, scores = np.asarray(row["obs"], dtype=np.float32), np.asarray(row["search"], dtype=float)
        start = perf_counter()
        measured = live(obs, row["indices"], scores, row["seat"], None)
        timings.append((perf_counter() - start) * 1000)
        values = {"raw_model": raw, "two_half_reference": reliable, "frozen": np.zeros_like(raw),
                  "mean_with_model": predict(heads["mean_with_model"], features),
                  "stable_with_model": predict(heads["stable_with_model"], features),
                  "stable_search": predict(heads["stable_search"], features[:, :-1])}
        if not np.allclose(measured[1:], values["stable_with_model"]):
            raise RuntimeError("Runtime scorer differs from the registered training projection")
        records = {}
        for name in design["arms"]:
            cutoff = design["raw_model_cutoff"] if name == "raw_model" else design["cutoff"]
            margins = values[name]
            prediction_error[name].append((pool, float(np.square(margins - reference).mean())))
            best = int(margins.argmax())
            changed = bool(margins[best] >= cutoff)
            gain = float(reference[best]) if changed else 0.
            action = row["indices"][best + 1 if changed else 0]
            parts[name].append((pool, changed, gain, action))
            records[name] = {"action": action, "reference_gap": gain}
        details.append({"pool": pool, "rival": owners[pool], "turn": row["turn"], "seat": row["seat"],
                        "alternatives": row["indices"], "reference": reference.tolist(), "arms": records})
    rivals = {rival: [pool for pool, value in owners.items() if value == rival] for rival in sorted(set(owners.values()))}
    results = {}
    for arm, records in parts.items():
        contrasts = {}
        for other in ("mean_with_model", "stable_search", "raw_model"):
            if arm != other:
                paired = [(pool, action_a != action_b, a - b, action_a)
                          for (pool, _, a, action_a), (_, _, b, action_b)
                          in zip(records, parts[other], strict=True)]
                contrasts[other] = estimate(paired, owners)
        errors = defaultdict(list)
        for pool, value in prediction_error[arm]:
            errors[pool].append(value)
        results[arm] = estimate(records, owners) | {
            "reference_rmse": float(np.sqrt(mean(mean(values) for values in errors.values()))),
            "by_rival": {rival: estimate([record for record in records if owners[record[0]] == rival], pools)
                         for rival, pools in rivals.items()}, "paired_gain_vs": contrasts}
    costs = {"count": len(timings), "median": float(np.median(timings)), "p95": float(np.quantile(timings, .95)),
             "max": max(timings)}
    return results, details, costs


def fit_scales(args, design, train, owners):
    spec = read(args.scaling_design)
    checksum = digest(args.scaling_design)
    roots = {rival: sorted(pool for pool, owner in owners.items() if owner == rival)
             for rival in sorted(set(owners.values()))}
    fitted = {}
    for name, path in spec["checkpoints"].items():
        checkpoint = Path(path)
        config_path = checkpoint.parent / "config.json"
        allowed = np.asarray(read(config_path)["action_indices"])
        review = EffectReview(checkpoint, allowed, act=False)
        parameters = sum(param.numel() for param in review.model.parameters())
        for budget in spec["total_training_pools"]:
            if budget % len(roots) or budget // len(roots) > min(map(len, roots.values())):
                raise ValueError("A scaling budget must split evenly across the registered families")
            pools = {pool for ranked in roots.values() for pool in ranked[:budget // len(roots)]}
            selected = [row for row in train if row[0] in pools]
            start = perf_counter()
            heads, summary = fit(design, review, selected)
            elapsed = perf_counter() - start
            config = args.output / f"scaling-{name}-{budget}.json"
            save(config, {"base_model": path, "base_sha256": digest(checkpoint),
                          "base_config_sha256": digest(config_path), "design_sha256": checksum,
                          "heads": heads, "parameters": parameters, "pools": sorted(pools),
                          "training": {"wall_seconds": elapsed, **summary},
                          "turns": design["turns"], "cutoff": design["cutoff"]})
            fitted[config] = digest(config)
    return fitted


def audit_scales(design, fitted, held, owners):
    results = {}
    for path, checksum in fitted.items():
        if digest(path) != checksum:
            raise ValueError("A fitted scaling contrast changed after training")
        config = read(path)
        source = Path(config["base_model"]).parent / "config.json"
        allowed = np.asarray(read(source)["action_indices"])
        live = OpportunityReview(path, allowed, act=False)
        scores, _, costs = evaluate(design, live.review, live, config["heads"], held, owners)
        results[path.stem] = {"fit_sha256": checksum, "parameters": config["parameters"],
                              "training": config["training"], "training_pools": len(config["pools"]),
                              "scores": scores["stable_with_model"], "windows_score_ms": costs}
    return results


def run(args):
    if args.output.exists():
        raise ValueError("The early opportunity fit needs a fresh output directory")
    design = read(args.design)
    if (design["stable_label"]["split"] != [[0, 4], [4, 8]]
            or not design["stable_label"]["require_nonzero_agreement"] or design["eval_reference"] != [8, 16]):
        raise ValueError("The terminal draws must use two pilot halves and a disjoint eight-draw reference")
    design_sha = digest(args.design)
    train, train_owners, inputs, coverage = load_fold(design, args.design.parent, "train", set())
    checkpoint = Path(design["base_model"])
    torch.set_num_threads(1)
    config_path = checkpoint.parent / "config.json"
    allowed = np.asarray(read(config_path)["action_indices"])
    review = EffectReview(checkpoint, allowed, act=False)
    cpu_start, start = process_time(), perf_counter()
    heads, fit_summary = fit(design, review, train)
    training = {"wall_seconds": perf_counter() - start, "cpu_seconds": process_time() - cpu_start, **fit_summary}
    config = args.output / "config.json"
    save(config, {"base_model": str(checkpoint), "base_sha256": digest(checkpoint),
                  "base_config_sha256": digest(config_path), "design_sha256": design_sha,
                  "heads": heads, "training": training, "inputs": inputs,
                  "turns": design["turns"], "cutoff": design["cutoff"]})
    lock = digest(config)
    fitted = fit_scales(args, design, train, train_owners) if args.scaling_design else {}
    held, held_owners, held_inputs, held_coverage = load_fold(design, args.design.parent, "held", set(train_owners))
    if set(held_owners.values()) & set(train_owners.values()):
        raise ValueError("Held rival policies must be disjoint from the training rival policies")
    results, details, elapsed = evaluate(design, review, OpportunityReview(config, allowed, act=False), heads, held, held_owners)
    candidate, gate = results[design["candidate"]], design["gate"]
    passes = {"changes": candidate["changes"] >= gate["minimum_changes"],
              "gain": candidate["gain"] >= gate["minimum_gain"],
              "ci": candidate["ci95"][0] > gate["minimum_ci_low"],
              "rivals": min(row["gain"] for row in candidate["by_rival"].values()) >= gate["minimum_rival_gain"],
              "latency": elapsed["p95"] <= gate["windows_score_p95_ms"]}
    if digest(config) != lock or digest(args.design) != design_sha:
        raise RuntimeError("Input changed after training")
    if fitted:
        save(args.output / "scaling-report.json", audit_scales(design, fitted, held, held_owners))
    save(args.output / "details.json", details)
    save(args.output / "report.json", {"fit": training, "scores": results, "windows_score_ms": elapsed,
         "training_config_sha256": lock, "held_inputs": held_inputs, "coverage": coverage | held_coverage,
         "gate": passes, "qualifies": all(passes.values()), "api_calls": 0, "acceptance": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scaling-design", type=Path)
    run(parser.parse_args())
