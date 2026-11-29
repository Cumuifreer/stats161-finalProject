"""Label exact in-game finalists after the submitted opposing action is known."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import numpy as np

from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..game import BATTLE, make_decision
from ..search import _key
from ..sim import SEATS, fingerprint
from .battle_finalist_matrix import BRIDGE, MatrixWorker
from .terminal_gate_audit import digest


def trials_for(setups, observed, draws, styles, seed_tag):
    trials, matched = [], []
    for world in setups:
        setup = world["setup"]
        foe = next(seat for seat in SEATS if seat != setup["seat"])
        view = next(view for view in world["views"] if view["seat"] == foe)
        decision = make_decision(BATTLE, view["raw"], view["templates"], foe)
        legal = {_key(action): action for action in decision.actions}
        actual = legal.get(_key(observed))
        if actual is None:
            continue
        number = len(matched)
        matched.append(setup)
        rng = Random(fingerprint([seed_tag, setup["seat"], setup["events"], setup["lineups"], number]))
        for style in styles:
            for draw in range(draws):
                seed = [rng.randrange(65536) for _ in range(4)]
                sample = rng.choices(world["replies"], world["mass"], k=1)[0]
                common = {"world": number, "style": style, "seed": seed, "hp": .75 if draw % 2 else .25}
                trials.extend((common | {"reply": actual}, common | {"reply": sample}))
    return matched, trials


def option_features(frame, actions, scores):
    anchor = actions[0]
    board = frame["worlds"][0]["setup"]["observation"]
    own_hp = fmean([float(mon.get("hp", 1.)) if mon else 0. for mon in board["active"]])
    foe_hp = fmean([float(mon.get("hp", 1.)) if mon else 0. for mon in board["opponents"]])
    slots = ("slot_0", "slot_1")

    def behavior(action, kind):
        return sum(action[slot]["type"] == kind for slot in slots)

    def protect(action):
        return sum(action[slot].get("move_id") in ("protect", "detect", "spikyshield", "kingsshield",
                                                 "banefulbunker", "obstruct", "silktrap") for slot in slots)

    return [[float(np.mean(column)), float(np.min(column)), float(np.ptp(column)), frame["turn"] / 5.,
             frame["legal_count"] / 100., own_hp, foe_hp, index / len(actions),
             float(action["slot_0"] != anchor["slot_0"]), float(action["slot_1"] != anchor["slot_1"]),
             behavior(action, "switch") - behavior(anchor, "switch"), protect(action) - protect(anchor)]
            for index, (action, column) in enumerate(zip(actions, scores.T, strict=True))]


def label(worker, frame, config, counts):
    counts["live_frames"] += 1
    all_scores = np.asarray(frame["scores"], dtype=float)
    eligible = np.flatnonzero((all_scores.mean(0) >= -config["mean_score_floor"]) &
                              (all_scores.min(0) >= -config["worst_score_floor"]))
    if len(eligible) < 2:
        counts["no_close_finalist"] += 1
        return None
    actions = [frame["options"][index] for index in eligible]
    matched, tests = trials_for(frame["worlds"], frame["observed_reply"], config["continuation_draws"],
                                config["styles"], "live-finalist-reference-v1")
    if not matched:
        counts["reply_outside_all_worlds"] += 1
        return None
    counts["public_matched_worlds"] += len(matched)
    counts["recorded_reply_in_original_menu"] += any(
        _key(frame["observed_reply"]) in set(map(_key, world["replies"])) for world in frame["worlds"])
    response = worker.call("action-effect", setups=matched, trials=tests, options=actions, budget_ms=25000)
    if "reason" in response:
        counts["terminal_" + response["reason"]] += 1
        return None
    outcomes = np.asarray(response["outcomes"], dtype=float)
    if outcomes.shape != (len(tests), len(eligible), 2) or not np.isin(outcomes[:, :, 0], (0., .5, 1.)).all():
        raise ValueError("The finalist continuation is incomplete")
    counts["terminal_branches"] += len(tests) * len(eligible)
    counts["labeled_frames"] += 1
    return {"round": frame["round"], "turn": frame["turn"], "features": option_features(frame, actions, all_scores[:, eligible]),
            "options": actions, "observed_reply": frame["observed_reply"], "trials": tests,
            "outcomes": outcomes[:, :, 0].tolist()}


def assemble(tasks, cards, design, output):
    counts, files = Counter(), {}
    with MatrixWorker() as worker:
        worker.call("configure", cards=cards)
        for cohort, root, path, expected in tasks:
            if digest(path) != expected:
                raise ValueError("One of the captured full matches was modified")
            pairs = []
            for game in read(path)["games"]:
                rows = [row for frame in game["finalists"] if (row := label(worker, frame, design, counts))]
                pairs.append({"actor": game["actor"], "rows": rows, "winner": game["winner"]})
            output_file = output / f"{root}.json"
            save(output_file, {"cohort": cohort, "root": root, "games": pairs})
            files[str(root)] = digest(output_file)
            print(cohort, root, "retained", sum(len(game["rows"]) for game in pairs), "paired finalist matrices", flush=True)
    return counts, files


def run(args):
    if args.output.exists() or args.workers < 1:
        raise ValueError("Use a fresh label directory and positive workers")
    spec = read(args.design)
    cards = read(CATALOG)
    jobs, pools, source = [], {}, {}
    for cohort in spec["cohorts"]:
        if cohort["fold"] != args.fold:
            continue
        key = cohort["key"]
        folder = args.design.parent / f"live-finalist-capture-{key}"
        registration, completed = (folder / name for name in ("registration.json", "completed.json"))
        reg, done = read(registration), read(completed)
        if (reg["fold"] != args.fold or reg["opponent"] != cohort["rival"] or reg["pools"] != done["pools"]
                or done["full_games"] != 2 * cohort["pairs"] or reg["max_api_attempts"] or done["api_attempts"]
                or set(done["pools"]) != {str(seed) for seed in range(cohort["seed"], cohort["seed"] + cohort["pairs"])}
                or not set(pools.values()).isdisjoint(done["pools"].values())):
            raise ValueError("The source cohort differs from the registered division")
        pools.update(done["pools"])
        source.update({str(path): digest(path) for path in (registration, completed)})
        for root, item in done["files"].items():
            jobs.append((cohort["rival"], root, folder / "pairs" / item["file"], item["sha256"]))
    if not jobs:
        raise ValueError("There are no source matches for this split")
    inputs = source | {str(path): digest(path) for path in (Path(__file__), args.design, BRIDGE, CATALOG)}
    save(args.output / "registration.json", {"pools": pools, "inputs": inputs, "fold": args.fold})
    start, counts, files = perf_counter(), Counter(), {}
    for partial_counts, partial_files in parallel(assemble, jobs, args.workers, cards, spec, args.output / "pairs"):
        counts.update(partial_counts)
        files.update(partial_files)
    if files.keys() != pools.keys() or any(digest(Path(path)) != sha for path, sha in inputs.items()):
        raise RuntimeError("The label input changed or some registered match pairs are missing")
    save(args.output / "report.json", {"pools": pools, "files": files, "counts": dict(counts),
         "source_games": 2 * len(pools), "wall_seconds": perf_counter() - start, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", choices=("calibration", "train", "held"), required=True)
    parser.add_argument("--workers", type=int, required=True)
    run(parser.parse_args())
