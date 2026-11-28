"""Cross-fit value corrections for the frozen search's actual finalist set."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
import torch

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from ..search import _key
from ..sim import SEATS
from .battle_opportunity import fit_ridge, predict
from .terminal_gate_audit import digest


TARGETS = ("observed", "prior", "mixed")
ARMS = ("frozen", "closest", *TARGETS)


def fold(folder, design, label):
    registration, report = (folder / file for file in ("registration.json", "report.json"))
    reg, result = read(registration), read(report)
    draws = read(design)["continuation_draws"]
    if draws < 2 or draws % 2:
        raise ValueError("Independent half checks require an even number of draws")
    pools = reg["pools"]
    if (reg["fold"] != label or result["api_attempts"] or pools != result["pools"]
            or reg["inputs"].get(str(design)) != digest(design) or set(pools) != set(result["files"])
            or len(set(pools.values())) != len(pools) or result["source_games"] != 2 * len(pools)):
        raise ValueError("The label data differs from its registered scope")
    inputs = {str(path): digest(path) for path in (registration, report)}
    pairs = []
    for seed, sha in result["files"].items():
        path = folder / "pairs" / f"{seed}.json"
        if digest(path) != sha:
            raise ValueError("A label shard changed")
        inputs[str(path)] = sha
        item = read(path)
        if item["root"] != seed or {game["actor"] for game in item["games"]} != set(SEATS) or len(item["games"]) != 2:
            raise ValueError("The label shard does not contain the complete pair")
        for game in item["games"]:
            for row in game["rows"]:
                features, values = np.asarray(row["features"], dtype=float), np.asarray(row["outcomes"], dtype=float)
                if (features.shape != (len(row["options"]), 12) or not np.isfinite(features).all()
                        or values.shape != (len(row["trials"]), len(features))
                        or not np.isin(values, (0., .5, 1.)).all() or not len(values) or len(values) % (2 * draws)
                        or not np.array_equal(features[0, :3], np.zeros(3))):
                    raise ValueError("An observed/prior target is missing the frozen anchor or paired draws")
                for before, after in zip(row["trials"][::2], row["trials"][1::2], strict=True):
                    if {k: v for k, v in before.items() if k != "reply"} != {
                            k: v for k, v in after.items() if k != "reply"}:
                        raise ValueError("Observed and prior branches disagree on their draw")
                actual = _key(row["observed_reply"])
                if any(_key(trial["reply"]) != actual for trial in row["trials"][::2]):
                    raise ValueError("An observed trial does not use the executed reply")
                against_observed, against_prior = values[::2].mean(0), values[1::2].mean(0)
                row["x"] = features[1:]
                row["targets"] = np.stack((against_observed[1:] - against_observed[0],
                                           against_prior[1:] - against_prior[0]), axis=1)
                blocks = values.reshape(-1, draws, 2, len(features))
                row["halves"] = []
                for half in np.split(blocks, 2, axis=1):
                    observed_and_prior = half.mean(axis=(0, 1))
                    row["halves"].append((observed_and_prior[:, 1:] - observed_and_prior[:, :1]).T)
        pairs.append(item)
    if sum(len(game["rows"]) for item in pairs for game in item["games"]) != result["counts"]["labeled_frames"]:
        raise ValueError("Some recorded frames are missing")
    return pairs, pools, inputs, result


def fit(pairs, name, penalty):
    per_family = Counter(item["cohort"] for item in pairs if any(game["rows"] for game in item["games"]))
    vectors, gains, weights = [], [], []
    for item in pairs:
        rows = [row for game in item["games"] for row in game["rows"]]
        for row in rows:
            targets = row["targets"]
            delta = targets[:, TARGETS.index(name)] if name != "mixed" else targets.mean(1)
            vectors.extend(row["x"])
            gains.extend(delta)
            weights.extend([1. / (per_family[item["cohort"]] * len(rows) * len(delta))] * len(delta))
    if len(vectors) < 2:
        raise ValueError("The value head needs more exact training alternatives")
    return fit_ridge(np.asarray(vectors), np.asarray(gains), np.asarray(weights), penalty)


def calibrate(pairs, config):
    families = {item["cohort"] for item in pairs}
    if len(families) < 2:
        raise ValueError("Calibration requires at least two independent source families")
    validation = {arm: [] for arm in ARMS if arm != "frozen"}
    for family in sorted(families):
        train = [item for item in pairs if item["cohort"] != family]
        held = [item for item in pairs if item["cohort"] == family]
        heads = {name: fit(train, name, config["ridge"]) for name in TARGETS}
        for item in held:
            for game in item["games"]:
                for row in game["rows"]:
                    validation["closest"].append(float(row["x"][:, 0].max()))
                    for name, head in heads.items():
                        validation[name].append(float(predict(head, row["x"]).max()))
    quantile = config["threshold_quantile"]
    cut = {arm: float(np.quantile(values, quantile)) for arm, values in validation.items()}
    for name in TARGETS:
        cut[name] = max(config["ridge_min_effect"], cut[name])
    return {name: fit(pairs, name, config["ridge"]) for name in TARGETS}, cut


def select(rows, scores, cutoff):
    for row in rows:
        values = scores(row["x"])
        winner = int(np.argmax(values))
        if values[winner] >= cutoff:
            return row["targets"][winner]
    return None


def evaluate(pairs, heads, cut):
    families = sorted({item["cohort"] for item in pairs})
    data = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for family in ("all", *families):
            values = []
            choices = []
            for item in pairs:
                if family != "all" and item["cohort"] != family:
                    continue
                block = []
                for game in item["games"]:
                    chosen = None
                    if arm != "frozen":
                        scores = (lambda x: x[:, 0]) if arm == "closest" else (lambda x: predict(heads[arm], x))
                        chosen = select(game["rows"], scores, cut[arm])
                    if chosen is not None:
                        choices.append(chosen.tolist())
                    block.append(chosen if chosen is not None else np.zeros(2))
                values.append(np.asarray(block).mean(0).tolist())
            observed, prior = zip(*values, strict=True)
            mixed = [(left + right) / 2. for left, right in values]
            risks = [observed, prior, mixed]
            data[arm][family] = {name: {"gain": fmean(y), "ci95": mean_ci(y)} for name, y in zip(TARGETS, risks, strict=True)}
            data[arm][family].update(pools=len(values), source_games=2 * len(values), changed_games=len(choices))
    return data


def signal(pairs, floor):
    """Select by one half of the matched rollouts and score on independent draws."""
    study = {}
    for mode in (*TARGETS, "agree"):
        estimates, counts = {}, Counter()
        for item in pairs:
            values = []
            for game in item["games"]:
                outcome = None
                for row in game["rows"]:
                    selecting, measuring = row["halves"]
                    observed, prior = selecting.T
                    if mode == "agree":
                        index = int(observed.argmax())
                        if index != int(prior.argmax()) or min(observed[index], prior[index]) < floor:
                            continue
                    else:
                        scores = selecting.mean(1) if mode == "mixed" else selecting[:, TARGETS.index(mode)]
                        index = int(scores.argmax())
                        if scores[index] < floor:
                            continue
                    outcome = measuring[index]
                    counts[item["cohort"]] += 1
                    break
                values.append(outcome if outcome is not None else np.zeros(2))
            estimates.setdefault(item["cohort"], []).append(np.asarray(values).mean(0))
        study[mode] = {}
        for family, values in [*estimates.items(), ("all", [x for part in estimates.values() for x in part])]:
            observed, prior = np.asarray(values).T
            lanes = [observed, prior, (observed + prior) / 2.]
            study[mode][family] = {"selected": sum(counts.values()) if family == "all" else counts[family],
                **{key: {"gain": fmean(x), "ci95": mean_ci(list(x))} for key, x in zip(TARGETS, lanes, strict=True)}}
    return study


def run(args):
    if args.output.exists():
        raise ValueError("Use a new fit directory")
    config = read(args.design)["fit"]
    torch.set_num_threads(1)
    train, train_pools, train_inputs, train_report = fold(args.train, args.design, "train")
    started = perf_counter()
    heads, cut = calibrate(train, config)
    fitted = args.output / "selection.json"
    save(fitted, {"heads": heads, "cutoff": cut, "fit_seconds": perf_counter() - started,
                  "inputs": train_inputs, "design_sha256": digest(args.design), "train": train_report["counts"]})
    signature = digest(fitted)
    held, held_pools, inputs, held_report = fold(args.held, args.design, "held")
    if not set(train_pools.values()).isdisjoint(held_pools.values()) or not {
            item["cohort"] for item in train}.isdisjoint(item["cohort"] for item in held):
        raise ValueError("The holdout includes a familiar training source or pool")
    effects = evaluate(held, heads, cut)
    signal_design = read(args.signal_design)
    if signal_design["label_design_sha256"] != digest(args.design) or signal_design["holdout_modes"] != [*TARGETS, "agree"]:
        raise ValueError("The independent-draw opportunity check differs from its registered design")
    opportunity = signal(held, signal_design["minimum_half_gain"])
    primary = effects["mixed"]["all"]
    by_family = [measure["mixed"]["gain"] for family, measure in effects["mixed"].items() if family != "all"]
    conditions = {
        "changed_games": primary["changed_games"] >= config["minimum_changed_games"],
        "minimum_gain": primary["mixed"]["gain"] >= config["minimum_gain"],
        "positive_lower_ci": primary["mixed"]["ci95"][0] > 0.,
        "positive_observed_effect": primary["observed"]["gain"] >= 0.,
        "nonnegative_families": sum(gain >= 0. for gain in by_family) >= config["minimum_nonnegative_families"],
        "no_large_family_loss": min(by_family) >= -.01,
    }
    if digest(fitted) != signature or any(digest(Path(path)) != sha for path, sha in (inputs | train_inputs).items()):
        raise RuntimeError("A fit or holdout label changed during the evaluation")
    save(args.output / "report.json", {"selection_sha256": signature, "held_inputs": inputs, "held": held_report["counts"],
         "effects": effects, "gate": conditions, "qualified": all(conditions.values()),
         "opportunity": opportunity, "signal_design_sha256": digest(args.signal_design),
         "new_acceptance_pools": 0, "api_attempts": 0})
    print({arm: group["all"] for arm, group in effects.items()}, conditions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("design", "signal-design", "train", "held", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    run(parser.parse_args())
