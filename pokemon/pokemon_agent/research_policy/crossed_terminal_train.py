"""Fit pooled and continuation-conditioned distributions on identical crossed terminal labels."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..sim import SEATS
from . import battle_action_effect_train as effects
from . import battle_horizon_train as horizon
from . import crossed_terminal_labels as collector
from . import paired_terminal_distribution as recipe
from .terminal_gate_audit import digest


ARMS = ("pooled", "crossed")
STYLE_COUNT = len(collector.STYLES)
THRESHOLD = .04


def frame(row, fold, seat):
    base = recipe.BASE_FRAME(row, "held", seat)
    values = np.asarray(row["values"], dtype=np.float32)[..., 0]
    gaps = values[..., 1:] - values[..., :1]
    group_styles = [g["style"] for g in row["groups"]]
    weights = np.asarray(row["weights"])
    if set(group_styles) != set(collector.STYLES) or len(row["seeds"]) != collector.REPEATS:
        raise ValueError("Every observed move needs all four continuations and independent seed halves")
    hist = np.zeros((len(base["valid"]) - 1, STYLE_COUNT, 2, len(recipe.SUPPORT)), dtype=np.float32)
    for style in collector.STYLES:
        mask = np.asarray(group_styles) == style
        local = weights[mask]
        if not np.isclose(local.sum(), 1 / STYLE_COUNT):
            raise ValueError("Each style needs the same normalized public-world mass")
        local = local / local.sum()
        for half in range(2):
            drawn = gaps[mask, 2 * half:2 * (half + 1)]
            hist[:gaps.shape[-1], style, half] = np.einsum("g,gran->an", local, drawn[..., None] == recipe.SUPPORT) / 2
    if not np.allclose(hist[base["valid"][1:]].sum(-1), 1):
        raise ValueError("The crossed histogram must cover every legal signed terminal outcome")
    return base | {"crossed_histogram": hist, "turn": row["turn"], "seat_index": SEATS.index(seat)}


class CrossedDistribution(recipe.PairedDistribution):
    def __init__(self, body):
        super().__init__(body)
        self.distribution[-1] = nn.Linear(128, STYLE_COUNT * len(recipe.SUPPORT))

    def compare(self, obs, moves, margins):
        context = self.body.context(obs)
        joint = self.action_context(context, moves)
        midpoint = (joint[:, 1:] + joint[:, :1]) / 2
        difference = joint[:, 1:] - joint[:, :1]
        relative = margins[:, 1:] - margins[:, :1]
        shape = (*difference.shape[:2], STYLE_COUNT, len(recipe.SUPPORT))
        forward = self.distribution(torch.cat((midpoint, difference, relative), -1)).reshape(shape)
        reverse = self.distribution(torch.cat((midpoint, -difference, -relative), -1)).reshape(shape)
        return (forward + reverse.flip(-1)) / 2


def from_reference(path, allowed):
    config = read(path.parent / "config.json")
    if config["action_indices"] != allowed:
        raise ValueError("The source checkpoint uses a different joint-action vocabulary")
    model = CrossedDistribution(recipe.EntityPolicy(**config["network"]))
    weights = torch.load(path, map_location="cpu", weights_only=True)
    weights["distribution.3.weight"] = weights["distribution.3.weight"].repeat(STYLE_COUNT, 1)
    weights["distribution.3.bias"] = weights["distribution.3.bias"].repeat(STYLE_COUNT)
    model.load_state_dict(weights, strict=True)
    return model.cuda(), config


def loss(logits, data, support, arm):
    observed = data["crossed_histogram"].mean(3)
    target = observed if arm == "crossed" else observed.mean(2, keepdim=True).expand_as(observed)
    prob = logits.float().log_softmax(-1)
    error = prob.exp() @ support - target @ support
    loss_by_style = 4 * error.square() - (target * prob).sum(-1)
    return loss_by_style[data["valid"][:, 1:]].mean()


def eligible(data):
    search = data["margins"][:, 1:]
    return data["valid"][:, 1:] & (search[..., 0] >= -.20) & (search[..., 1] >= -.40)


def expected(probabilities, data):
    support = torch.as_tensor(recipe.SUPPORT, dtype=torch.float32, device=probabilities.device)
    return probabilities @ support, data["crossed_histogram"] @ support


def metrics(probabilities, data, rows):
    estimates, halves = expected(probabilities, data)
    actual = halves.mean(-1)
    mask = data["valid"][:, 1:]
    usable = eligible(data)
    rank = torch.where(usable, estimates.min(-1).values, -torch.inf)
    best, chosen = rank.max(-1)
    values = actual.mean(-1)[torch.arange(len(rows), device=chosen.device), chosen]
    chosen_gains = torch.where(best >= THRESHOLD, values, 0.).tolist()
    return {"gap_mae": float((estimates - actual).abs()[mask].mean()),
            "diagonal_to_full_mae": float((actual[..., (0, 3)].mean(-1) - actual.mean(-1)).abs()[mask].mean()),
            "mean": {"effect_by_pool": effects.pool_gain(chosen_gains, rows)[0]}}


def actions(scores, data, rows, pools, observed):
    keep = eligible(data).cpu().numpy()
    seat = data["seat_index"].cpu().tolist()
    turns = data["turn"].cpu().tolist()
    scores = np.where(keep, np.asarray(scores), -np.inf)
    best = scores.argmax(-1)
    accepted = scores[np.arange(len(best)), best] >= THRESHOLD
    selected = {}
    for i in sorted(np.flatnonzero(accepted), key=lambda index: turns[index]):
        pool, _, _ = rows[i]
        selected.setdefault((pool, seat[i]), observed[i, best[i]])
    zero = np.zeros((STYLE_COUNT, 2))
    by_pool = {pool: (selected.get((pool, 0), zero) + selected.get((pool, 1), zero)) / 2 for pool in pools}
    return by_pool, len(selected)


def summarize(values, groups):
    result = {}
    for opponent, pools in groups.items():
        array = np.stack([values[pool] for pool in pools])
        mean_gain = array.mean(axis=(1, 2))
        split = array.mean(1).T
        result[opponent] = {"pools": len(pools), "mean": float(mean_gain.mean()), "pool_ci95": mean_ci(mean_gain.tolist()),
                            "seed_halves": [{"mean": float(half.mean()), "pool_ci95": mean_ci(half.tolist())} for half in split],
                            "style_by_seed_half": array.mean(0).tolist()}
    return result


def style_reliability(halves, labels, test, groups):
    factors = {
        "actor_policy": np.array([-.5, -.5, .5, .5]),
        "rival_policy": np.array([-.5, .5, -.5, .5]),
        "interaction": np.array([.5, -.5, -.5, .5]),
    }
    usable = eligible(test).cpu().numpy()
    results = {}
    for name, contrast in factors.items():
        effect = np.einsum("ngsh,s->ngh", halves, contrast)
        reliable = effect[..., 0] * effect[..., 1]
        noise = (effect[..., 0] - effect[..., 1]) ** 2 / 2
        pool_repeat, pool_noise = {}, {}
        for i, (pool, _, _) in enumerate(labels):
            pool_repeat.setdefault(pool, []).extend(reliable[i, usable[i]].tolist())
            pool_noise.setdefault(pool, []).extend(noise[i, usable[i]].tolist())
        results[name] = {}
        for cohort, pools in groups.items():
            observed = [p for p in pools if pool_repeat.get(p)]
            values = [mean(pool_repeat[p]) for p in observed]
            results[name][cohort] = {"pools_with_eligible_actions": len(observed),
                                     "signal_cross_product": mean(values) if values else None,
                                     "signal_ci95": mean_ci(values),
                                     "sampling_noise": mean(mean(pool_noise[p]) for p in observed) if observed else None}
    return results


def fit(args):
    if args.output.exists() or not torch.cuda.is_available():
        raise ValueError("Fit on CUDA in a fresh directory")
    started = perf_counter()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    design, spec = read(args.data_design), read(args.fit_design)
    if (spec["data_sha256"] != digest(args.data_design) or not spec["evaluation_steps"]
            or spec["evaluation_steps"][-1] != spec["steps"] or spec["api_attempts"] or spec["gate_margin"] != THRESHOLD
            or spec["arms"] != list(ARMS)):
        raise ValueError("The paired study and fixed update schedule must be registered")
    paths = [args.data_design.parent / name for name in design["panels"]]
    held_pools = {}
    for folder in paths:
        registration = read(folder / "registration.json")
        locked = registration["inputs"]["crossed_labels"]
        if locked["method"] != collector.method() or any(digest(Path(p)) != h for p, h in locked["files"].items()):
            raise ValueError("A crossed continuation course changed after registration")
        if registration["split"] == "held":
            held_pools[registration["opponent"]] = list(registration["pools"].values())
    all_pools = [p for cohort in held_pools.values() for p in cohort]
    if len(all_pools) != len(set(all_pools)):
        raise ValueError("The reliability holdout pools must be independent")
    all_groups = {"all": all_pools, **held_pools}
    with patch.object(effects, "frame", frame):
        rows, inputs, cohorts = effects.load_panels(paths)
    trace_path = Path(spec["trajectories"])
    auxiliary, trajectory, _, trace_data, subsets = horizon.load_data(trace_path, "cuda")
    if set(trajectory["pools"].values()).intersection(pool for split in rows.values() for pool, _, _ in split):
        raise ValueError("No crossed fold may overlap the auxiliary trajectories")
    checkpoints = list(map(Path, spec["starting_weights"]))
    files = [Path(__file__), args.fit_design, args.data_design, Path(recipe.__file__), *checkpoints,
             trace_path / "registration.json", trace_path / "completed.json", *(p.parent / "config.json" for p in checkpoints)]
    inputs.update({str(path): digest(path) for path in files})
    if any(inputs[str(path)] != spec["start_sha256"][path.as_posix()] for path in checkpoints):
        raise ValueError("The training start changed")
    save(args.output / "registration.json", {"inputs": inputs, "cohorts": cohorts,
         "menus": {key: len(items) for key, items in rows.items()}, "held_pools": held_pools,
         "auxiliary_opponent_families": auxiliary["families"], "auxiliary_train_pools": auxiliary["train_pools"],
         "hardware": torch.cuda.get_device_name(), "api_attempts": 0})
    tables = {side: effects.table(block, "cuda") for side, block in rows.items()}
    test = tables["held"]
    labels = rows["held"]
    support = torch.as_tensor(recipe.SUPPORT, dtype=torch.float32, device="cuda")
    halves = (test["crossed_histogram"] @ support).cpu().numpy()
    reliability = style_reliability(halves, labels, test, all_groups)
    oracle = {}
    for key, estimates in {"diagonal": halves[:, :, (0, 3), 0].mean(-1),
                           "crossed_mean": halves[..., 0].mean(-1),
                           "crossed_worst": halves[..., 0].min(-1)}.items():
        selected, count = actions(estimates, test, labels, all_pools, halves)
        oracle[key] = {"nominations": count,
                       "development": {group: {"nomination_sample": stats["seed_halves"][0],
                                                "independent_sample": stats["seed_halves"][1],
                                                "style_independent_means": [v[1] for v in stats["style_by_seed_half"]]}
                                       for group, stats in summarize(selected, all_groups).items()}}
    reports, paired, initial = {}, {}, {}
    for path in checkpoints:
        estimates_by_arm = {}
        for arm in ARMS:
            torch.manual_seed(spec["seed"])
            model, config = from_reference(path, trajectory["action_indices"])
            name = f"width-{config['network']['width']}-{arm}"
            if arm == ARMS[0]:
                diagnosis = recipe.predict(model, *(test[col] for col in ("obs", "actions", "margins")))
                start_rank = (diagnosis @ support).min(-1).values.cpu().numpy()
                baseline, count = actions(start_rank, test, labels, all_pools, halves)
                initial[str(config["network"]["width"])] = {"nominations": count, "development": summarize(baseline, all_groups)}
                del diagnosis
            with patch.multiple(recipe, comparison_loss=loss, measures=metrics, LR=spec["lr"]):
                history = recipe.train(model, tables, labels, trace_data, subsets["full"], spec, arm)
            output = args.output / name
            state = output / "selected.pt"
            parameters = sum(p.numel() for p in model.parameters())
            save(output / "config.json", config | {"parameters": parameters, "crossed_style_objective": arm})
            torch.save(model.state_dict(), state)
            prediction = recipe.predict(model, *(test[col] for col in ("obs", "actions", "margins"))).cpu().numpy() @ recipe.SUPPORT
            estimates_by_arm[arm] = {}
            arm_results = {}
            for kind, rank in {"mean": prediction.mean(-1), "worst_style": prediction.min(-1)}.items():
                predicted, changed = actions(rank, test, labels, all_pools, halves)
                estimates_by_arm[arm][kind] = predicted
                arm_results[kind] = {"nominations": changed, "development": summarize(predicted, all_groups)}
            reports[name] = history | {"parameters": parameters, "sha256": digest(state), "evaluation": arm_results,
                             "paired_samples": spec["steps"] * spec["pair_batch"],
                             "trajectory_samples": spec["steps"] * spec["trajectory_batch"]}
            save(output / "training.json", reports[name])
            print(name, {k: v["development"]["all"] for k, v in arm_results.items()}, flush=True)
            del model
        left, right = estimates_by_arm["crossed"]["worst_style"], estimates_by_arm["pooled"]["worst_style"]
        paired[str(config["network"]["width"])] = {
            "versus_pooled": summarize({pool: left[pool] - right[pool] for pool in all_pools}, all_groups),
            "versus_start": summarize({pool: left[pool] - baseline[pool] for pool in all_pools}, all_groups),
        }
    if any(digest(Path(path)) != sha for path, sha in inputs.items()):
        raise RuntimeError("An input changed during the crossed fit")
    qualification = {}
    gate = spec["qualification"]
    for width, contrasts in paired.items():
        outcome = reports[f"width-{width}-crossed"]["evaluation"]["worst_style"]
        conditions = {
            "minimum_nominated_games": outcome["nominations"] >= gate["minimum_nominated_games"],
            "absolute_gain_lower_ci95_strictly_positive":
                outcome["development"]["all"]["pool_ci95"][0] > 0,
            "paired_gain_over_pooled_lower_ci95_strictly_positive":
                contrasts["versus_pooled"]["all"]["pool_ci95"][0] > 0,
            "each_held_opponent_minimum_point_estimate":
                all(outcome["development"][rival]["mean"] >= gate["each_held_opponent_minimum_point_estimate"]
                    for rival in held_pools),
        }
        qualification[width] = conditions | {"eligible_for_full_matches": all(conditions.values())}
    save(args.output / "report.json", {"models": reports, "crossed_worst_comparisons": paired, "frozen_start": initial,
         "held_sample_selection_check": oracle, "style_reliability": reliability, "qualification": qualification,
         "wall_seconds": perf_counter() - started, "api_attempts": 0,
         "scope": "decision labels only, never full-match fitness"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-design", "fit-design", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    fit(parser.parse_args())
