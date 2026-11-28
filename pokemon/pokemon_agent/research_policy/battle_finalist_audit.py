"""Check matched setup, clock safety and overall effects of a Battle finalist intervention."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..game import BATTLE, DRAFT, PREVIEW
from ..paired_stats import exact_cluster_interval
from ..sim import SEATS, fingerprint
from .battle_finalists import MODEL_MARGIN, SCORE_MARGIN
from .battle_finalist_fit import read_panels, scores, tensors
from .native_preview_search import ANCHOR


def check_match(reference, candidate):
    setup = ("roster", "lineups", "battle_seed", "actor", "first")
    if any(reference[key] != candidate[key] for key in setup):
        raise ValueError("An actor, draft, lineup or Battle seed changed")
    for side in candidate["counts"].values():
        if side[DRAFT] != 6 or side[PREVIEW] != 1 or side[BATTLE] < 1:
            raise ValueError("One of the three gameplay phases was missing")
        if any(key for key, n in side.items() if n and ("timeout" in key or key == "bank_forfeit")):
            raise RuntimeError("The finalist comparison exceeded clock budgets")


def judge(folder, design):
    from .reply_guard_fixed_setup import FINALIST_RESERVE_ARM

    shadow = design.get("shadow", FINALIST_RESERVE_ARM)
    registration, matches = (read(folder / key) for key in ("registration.json", "matches.json"))
    pools = matches["pools"]
    spec = design["groups"][folder.name]
    record = matches["records"]
    if (pools != registration["pools"] or fingerprint(list(pools.values())) != spec["pool_order_sha256"]
            or set(pools) != {str(root) for root in range(spec["seed"], spec["seed"] + spec["pairs"])}
            or list(record) != design["arms"] or registration["frozen"]["opponents"] != spec["opponents"]):
        raise RuntimeError("The full-match result does not match its prior registration")
    summary = {}
    for defender in spec["opponents"]:
        models, counts = {}, {}
        for arm, cases in record.items():
            if cases.keys() != pools.keys() or any(set(group) != set(spec["opponents"]) for group in cases.values()):
                raise ValueError("An arm omitted a required card pool or defender")
            instances, timing = [], []
            clock, diagnostics = Counter(), Counter()
            for root in pools:
                anchor = {g["actor"]: g for g in record["frozen"][root][defender]}
                pair = cases[root][defender]
                if len(pair) != 2 or {g["actor"] for g in pair} != set(SEATS):
                    raise ValueError("A match block requires both actor seats")
                for game in pair:
                    seat = game["actor"]
                    check_match(anchor[seat], game)
                    diagnostics.update(game.get("finalist_metrics", {}))
                    clock["games_with_model_change"] += bool(game.get("finalist_metrics", {}).get("changed"))
                    timing.extend(game["clocks"][seat][BATTLE])
                instances.append(sum(g["actor"] == g["winner"] for g in pair))
            counts[arm] = instances
            models[arm] = {"wins": sum(instances), "games": 2 * len(instances),
                           "paired_ci95": mean_ci([value / 2 for value in instances]),
                           "conservative_pool_ci95": exact_cluster_interval(instances),
                           "battle_p95_ms": float(np.quantile(timing, .95)),
                           "counts": dict(diagnostics), **clock}
        paired = {}
        for arm in design["arms"][1:]:
            for control in ("frozen", shadow, design["arms"][2]):
                if arm == control:
                    continue
                delta = [(a - b) / 2 for a, b in zip(counts[arm], counts[control], strict=True)]
                paired[f"{arm} vs {control}"] = {"gain": mean(delta), "paired_ci95": mean_ci(delta)}
            if arm != shadow:
                tally = Counter()
                for root in pools:
                    baseline = {g["actor"]: g for g in record[shadow][root][defender]}
                    for game in record[arm][root][defender]:
                        seat = game["actor"]
                        changed = "with_change" if game.get("finalist_metrics", {}).get("changed") else "without_change"
                        tally[changed] += 1
                        tally[changed + "_net_wins"] += int(game["winner"] == seat) - int(baseline[seat]["winner"] == seat)
                models[arm]["outcomes_by_intervention"] = dict(tally)
        summary[defender] = {"models": models, "comparisons": paired}
    return {"opponents": summary, "wall_seconds": matches["wall_seconds"], "pool_count": len(pools)}


def aggregate(paths, arms):
    rng = np.random.default_rng(34700)
    draws = np.zeros((8000, len(arms)))
    total = np.zeros(len(arms))
    games = 0
    for folder in paths:
        match = read(folder / "matches.json")
        records = match["records"]
        paired = np.array([[sum(g["actor"] == g["winner"] for pair in records[arm][root].values()
                                for g in pair) for arm in arms] for root in match["pools"]])
        games += sum(len(pair) for groups in records["frozen"].values() for pair in groups.values())
        total += paired.sum(0)
        draws += paired[rng.integers(0, len(paired), (len(draws), len(paired)))].sum(1)
    stats = {arm: {"wins": int(total[i]), "games": games} for i, arm in enumerate(arms)}
    for i, arm in enumerate(arms[1:], 1):
        for j in range(min(i, 2)):
            delta = (draws[:, i] - draws[:, j]) / games
            stats[arm][f"vs_{arms[j]}"] = {"gain": float((total[i]-total[j])/games),
                                           "paired_ci95": np.quantile(delta, [.025, .975]).tolist()}
    return stats


def controller_transfer(frames):
    results = {}
    for source in (0, 1):
        trends = [dict(), dict()]
        switched = 0
        for row in frames:
            options = [i for i, (avg, worst) in enumerate(zip(row["mean_search"], row["worst_search"], strict=True))
                       if avg >= -SCORE_MARGIN and worst >= -.40]
            targets = np.asarray(row["targets"])
            chosen = max(options, key=lambda i: targets[i, source])
            switched += chosen != 0
            for destination in (0, 1):
                improvement = float(targets[chosen, destination] - targets[0, destination])
                trends[destination].setdefault(row["pool"], []).append(improvement)
        summaries = []
        for trend in trends:
            effects = list(map(mean, trend.values()))
            summaries.append({"gain": mean(effects), "paired_ci95": mean_ci(effects)})
        results[str(source)] = {"choice_changes": switched, "same": summaries[source], "other": summaries[1-source]}
    return results


def profile(panels, checkpoints, devices=None):
    import torch
    from time import perf_counter

    from .pikapro_league import load_policy

    torch.set_num_threads(1)
    if devices is None:
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    if ("cuda" in devices and not torch.cuda.is_available()
            or "mps" in devices and not torch.backends.mps.is_available()
            or len(set(devices)) != len(devices)):
        raise ValueError("Use distinct, available PyTorch devices")
    allowed = np.asarray(read(ANCHOR.parent / "config.json")["action_indices"])
    groups, _, _ = read_panels(panels, allowed)
    table = tensors(groups["held"], "cpu")
    obs, options, valid, target, usable = table
    oracle = target.masked_fill(~usable, -torch.inf).max(1).values.numpy()
    unrestricted = target.masked_fill(~valid, -torch.inf).max(1).values.numpy()
    floors = {"legal_finalist_positions": len(oracle), "viable_alternative_frames": int((usable[:, 1:].any(1)).sum()),
              "terminal_positive_alternative_frames": int((oracle > 0).sum()),
              "oracle_simulated_advantage": float(oracle.mean()),
              "all_finalist_oracle_simulated_advantage": float(unrestricted.mean()),
              "additional_positive_if_unrestricted": int(((unrestricted > 0) & (oracle <= 0)).sum()),
              "zero_effect_mae": target[valid].abs().mean().item()}
    results = {}
    with torch.inference_mode():
        for checkpoint in checkpoints:
            metrics, reference = {}, None
            for device in devices:
                model, _ = load_policy(checkpoint, allowed, device)
                model.eval()
                x, menu, gate = (value.to(device) for value in (obs, options, usable))
                for _ in range(4):
                    scores(model, x[:1], menu[:1])
                if device == "cuda":
                    torch.cuda.synchronize()
                elif device == "mps":
                    torch.mps.synchronize()
                times, choices = [], []
                for _ in range(3):
                    for i in range(len(x)):
                        started = perf_counter()
                        value = scores(model, x[i:i+1], menu[i:i+1]).masked_fill(~gate[i:i+1], -torch.inf)
                        gain, index = value.max(1)
                        choice = torch.where(gain >= MODEL_MARGIN, index, 0).item()
                        times.append((perf_counter() - started) * 1000)
                        choices.append(choice)
                if reference is None:
                    reference = choices
                metrics[device] = {"p95_ms": float(np.quantile(times, .95)), "n": len(choices),
                                   "same_as_reference": sum(a == b for a, b in zip(choices, reference, strict=True))}
            results[checkpoint.parent.name] = metrics
    return {"model_only_device_profile": results, "reference_device": devices[0], "available_choices": floors,
            "teacher_controller_transfer": controller_transfer(groups["held"]),
            "search_mean_margin": SCORE_MARGIN, "learned_margin": MODEL_MARGIN}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append")
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), action="append")
    args = parser.parse_args()
    if bool(args.design) != bool(args.run) or args.output.exists():
        parser.error("Provide both design and complete runs for match audit, and use a fresh output")
    runs = {}
    overall = {}
    if args.design is not None:
        design = read(args.design)
        runs = {folder.name: judge(folder, design) for folder in args.run}
        if runs.keys() != design["groups"].keys():
            raise ValueError("All registered runs must complete before reporting")
        overall = aggregate(args.run, design["arms"])
    save(args.output, {"runs": runs, "overall": overall,
         "diagnostics": profile(args.panel, args.checkpoint, args.device), "api_attempts": 0})
