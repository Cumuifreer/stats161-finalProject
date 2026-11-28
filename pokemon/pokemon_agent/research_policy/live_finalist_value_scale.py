"""Compare fixed Battle value network capacities on exact, replayed finalist menus."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
import torch

from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..game import BATTLE, PREVIEW, ident
from ..search import _key
from ..sim import FORMAT, SEATS, Showdown
from .battle_finalist_audit import check_match
from .battle_finalists import native_options
from .battle_horizon_audit import latency, load
from .live_finalist_fit import fold
from .pikapro_portable import native
from .pikapro_selfplay import shared_actions
from .terminal_gate_audit import digest
from .terminal_panel import views


def replay(engine, deck, indexed, rl, allowed, game, labels, counts):
    seat = game["actor"]
    rosters = {player: [deck[card] for card in game["roster"][player]] for player in SEATS}
    own = [ident(card["species"]) for card in rosters[seat]]
    response = engine.call("start", format=FORMAT, seed=game["battle_seed"], rosters=rosters,
                           search_seats=[seat], proxy_seats=[seat], proposal_seats=[seat])
    action_log = iter(game["trace"])
    wanted = {frame["round"]: frame for frame in labels}
    rows = []
    for round_no in range(1, 501):
        if response["ended"]:
            break
        pending, commands = views(response), {}
        frame = wanted.get(round_no)
        if frame is not None:
            decision, raw = pending[seat]
            evidence = raw["search"]
            if decision.phase != BATTLE or decision.observation["turn"] != frame["turn"] or evidence["force_switch"]:
                raise ValueError("The labelled finalist request no longer matches the recorded public view")
            options = [decision.validate(action) for action in frame["options"]]
            try:
                obs, indices = native_options(rl, allowed, indexed, own, seat, evidence, options)
            except (KeyError, ValueError, IndexError, StopIteration):
                counts["native_projection_miss"] += 1
            else:
                rows.append((frame, obs, indices))
        for player, (decision, _) in pending.items():
            if decision.phase == PREVIEW:
                commands[player] = decision.validate(game["lineups"][player])
                continue
            item = next(action_log)
            if (round_no, player, decision.observation["turn"]) != (item["round"], item["seat"], item["turn"]):
                raise ValueError("The source trace diverged from the executed actions")
            commands[player] = decision.validate(item["action"])
            if frame is not None and player == seat and _key(commands[player]) != _key(frame["options"][0]):
                raise ValueError("The scored menu does not start with the executed action")
        for player, action in commands.items():
            response = engine.call("choose", seat=player, action=action)
    if not response["ended"] or response["winner"] != game["winner"] or next(action_log, None) is not None:
        raise ValueError("A complete source game did not reproduce its recorded winner and trace")
    counts["full_games_replayed"] += 1
    return rows


def menus(args, cards, rl, allowed, labels, inputs):
    deck = {card["card_id"]: card for card in cards}
    indexed = {ident(card["species"]): card for card in cards}
    cohort_dirs = {}
    for panel in read(args.label_design)["cohorts"]:
        if panel["fold"] == "held":
            folder = args.label_design.parent / f"live-finalist-capture-{panel['key']}"
            complete = folder / "completed.json"
            inputs[str(complete)] = digest(complete)
            cohort_dirs[panel["rival"]] = folder, read(complete)
    counts, rows = Counter(), []
    with Showdown() as engine:
        for item in labels:
            root, family = item["root"], item["cohort"]
            folder, complete = cohort_dirs[family]
            facts = complete["files"][root]
            path = folder / "pairs" / facts["file"]
            if digest(path) != facts["sha256"]:
                raise ValueError("A recorded full game changed")
            inputs[str(path)] = facts["sha256"]
            by_seat = {game["actor"]: game for game in read(path)["games"]}
            for game in item["games"]:
                seat = game["actor"]
                source = by_seat[seat]
                check_match(source, source)
                if source["winner"] != game["winner"]:
                    raise ValueError("The source game and labels disagree on the winner")
                for frame, observation, indices in replay(engine, deck, indexed, rl, allowed, source, game["rows"], counts):
                    rows.append({"pool": root, "family": family, "seat": seat, "round": frame["round"],
                                 "obs": observation, "indices": indices, "targets": frame["targets"]})
    if len(labels) * 2 != counts["full_games_replayed"]:
        raise ValueError("The source split lost some of its games")
    counts["projected_menus"] = len(rows)
    return rows, counts


def tensors(rows):
    width = max(len(row["indices"]) for row in rows)
    obs = np.stack([row["obs"] for row in rows])
    acts = [row["indices"] + [row["indices"][0]] * (width - len(row["indices"])) for row in rows]
    return torch.as_tensor(obs), torch.as_tensor(acts)


@torch.inference_mode()
def predict(model, obs, actions, device):
    values = [model.probabilities(x.to(device), a.to(device)).cpu() for x, a in
              zip(obs.split(64), actions.split(64), strict=True)]
    return torch.cat(values).numpy()


def measure(rows, pools, predictions, margin):
    by_pool, selected = defaultdict(list), {}
    absolute, positive = [], []
    for row, predicted in zip(rows, predictions, strict=True):
        target = row["targets"].mean(axis=1)
        gap = predicted[1:len(row["indices"])] - predicted[0]
        winner = int(gap.argmax())
        absolute.append(np.abs(target - gap).tolist())
        positive.append(float(target[winner]))
        by_pool[row["pool"]].append((float(np.abs(target - gap).mean()), float(np.abs(target).mean())))
        if gap[winner] >= margin:
            selected.setdefault((row["pool"], row["seat"]), row["targets"][winner].tolist())
    pair_gains = [np.mean([selected.get((pool, seat), [0., 0.]) for seat in SEATS], axis=0).mean() for pool in pools]
    errors = [np.asarray(values).mean(0) for values in by_pool.values()]
    improvements = [float(zero - learned) for learned, zero in errors]
    return {"compared_alternatives": sum(map(len, absolute)), "scored_menus": len(rows),
            "changed_games_at_fixed_margin": len(selected), "always_best_alternative_mean": fmean(positive),
            "gap_mae": fmean(learned for learned, _ in errors), "zero_gap_mae": fmean(zero for _, zero in errors),
            "pool_mae_reduction_vs_zero": {"mean": fmean(improvements), "ci95": mean_ci(improvements)},
            "gated_effect_per_source_game": {"mean": fmean(pair_gains), "ci95": mean_ci(pair_gains)}}


def run(args):
    if args.output.exists() or args.output.suffix != ".json":
        raise ValueError("Use a new report file")
    torch.set_num_threads(1)
    spec = read(args.design)
    model_paths = list(map(Path, spec["models"]))
    device = args.device
    cards = read(CATALOG)
    package, rl, wheel = native(args.source, args.runtime)
    allowed = shared_actions(package.ActionSpace("gen9vgc"))
    labels, pools, inputs, report = fold(args.labels, args.label_design, "held")
    prior = Path(spec["trajectory_training_registration"])
    if not set(read(prior)["pools"].values()).isdisjoint(pools.values()):
        raise ValueError("The finalist pool intersects the trajectory model's training or selection data")
    paths = [args.design, args.label_design, Path(__file__), prior, CATALOG, *model_paths]
    for weight in model_paths:
        folder = weight.parent
        group = folder.name.rsplit("-", 1)[0]
        registration, summary = (folder.parent / file for file in ("registration.json", group + ".json"))
        if summary.is_file():
            receipt = read(summary)
        else:
            summary = folder.parent / "partial.json"
            receipt = read(summary)[group]
        trained = read(registration)
        if trained["inputs"].get(str(prior)) != digest(prior) or receipt["outcome"]["checkpoint_sha256"] != digest(weight):
            raise ValueError("The fixed model is not part of the declared training run")
        paths.extend([folder / "config.json", registration, summary])
    inputs.update({str(path): digest(path) for path in paths})
    started = perf_counter()
    rows, counts = menus(args, cards, rl, allowed, labels, inputs)
    counts["unprojected_menus"] = report["counts"]["labeled_frames"] - len(rows)
    if not rows or counts["native_projection_miss"] != counts["unprojected_menus"]:
        raise ValueError("Menu projection accounting differs from the registered held set")
    obs, actions = tensors(rows)
    results = {}
    for weight in model_paths:
        model = load(weight, allowed.tolist(), device)
        predictions = predict(model, obs, actions, device)
        timing = latency(model, obs, actions, device)
        stats = measure(rows, pools, predictions, spec["margin"])
        count = sum(parameter.numel() for parameter in model.parameters())
        results[weight.parent.name] = {"parameters": count, "measures": stats, "device_latency": timing}
        print(weight.parent.name, count, stats, timing, flush=True)
        del model
    if any(digest(Path(path)) != sha for path, sha in inputs.items()):
        raise RuntimeError("A locked finalist evaluation input changed while scoring")
    save(args.output, {"scope": "held development replay on exact live finalist menus", "inputs": inputs,
         "device": device, "native_wheel": wheel["sha256"], "models": results, "counts": dict(counts),
         "wall_seconds": perf_counter() - started, "new_pools": 0, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "label-design", "labels", "source", "runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), required=True)
    run(parser.parse_args())
