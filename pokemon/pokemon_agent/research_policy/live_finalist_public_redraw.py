"""Check a terminal selector using every public hypothesis before reading the reply label."""

import argparse
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import numpy as np

from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..search import _key
from ..sim import fingerprint
from .battle_finalist_matrix import BRIDGE, MatrixWorker
from .live_finalist_fit import fold
from .terminal_gate_audit import digest


def propose(worker, worlds, options, floor):
    trials = []
    for number, world in enumerate(worlds):
        setup = world["setup"]
        rng = Random(fingerprint(["all-worlds-prior-qualifier-v1", setup["seat"],
                                  setup["events"], setup["lineups"], number]))
        for style in (0, 3):
            for index in range(2):
                seed = [rng.randrange(65536) for _ in range(4)]
                reply = rng.choices(world["replies"], world["mass"], k=1)[0]
                trials.append({"world": number, "style": style, "seed": seed,
                               "reply": reply, "hp": .75 if index else .25})
    result = worker.call("action-effect", setups=[world["setup"] for world in worlds],
                         trials=trials, options=options, budget_ms=25000)
    if "reason" in result:
        return 0, 0, result["reason"]
    values = np.asarray(result["outcomes"], dtype=float)
    if values.shape != (len(trials), len(options), 2) or not np.isin(values[:, :, 0], (0., .5, 1.)).all():
        raise ValueError("Public continuation data is incomplete")
    scores = values[:, :, 0].mean(0)
    selected = int(scores.argmax())
    return selected if scores[selected] - scores[0] >= floor else 0, len(trials) * len(options), None


def choose(pairs, cards, settings):
    trials, choices, failures = 0, [], 0
    with MatrixWorker() as worker:
        worker.call("configure", cards=cards)
        for root, path, sha in pairs:
            if digest(path) != sha:
                raise ValueError("A source match changed")
            for game in read(path)["games"]:
                for frame in game["finalists"]:
                    scores = np.asarray(frame["scores"], dtype=float)
                    options = [action for action, mean, worst in zip(frame["options"], scores.mean(0), scores.min(0), strict=True)
                               if mean >= -settings["mean_score_floor"] and worst >= -settings["worst_score_floor"]]
                    if len(options) < 2:
                        continue
                    selected, n, reason = propose(worker, frame["worlds"], options, settings["advance_floor"])
                    trials += n
                    failures += reason is not None
                    if selected:
                        choices.append({"root": root, "actor": game["actor"], "round": frame["round"],
                                        "action": options[selected]})
                        break
    return trials, choices, failures


def run(args):
    if args.output.exists():
        raise ValueError("Use a fresh public-only redraw directory")
    design = read(args.design)
    config = read(args.redraw_design)
    if config["capture_design_sha256"] != digest(args.design):
        raise ValueError("The public-only redraw changed its source scope")
    started = perf_counter()
    source, jobs = {}, []
    for cohort in design["cohorts"]:
        if cohort["fold"] != "held":
            continue
        folder = args.design.parent / f"live-finalist-capture-{cohort['key']}"
        complete = folder / "completed.json"
        source[str(complete)] = digest(complete)
        for root, file in read(complete)["files"].items():
            jobs.append((root, folder / "pairs" / file["file"], file["sha256"]))

    branches, choices, failures = 0, [], 0
    settings = {key: design[key] for key in ("mean_score_floor", "worst_score_floor")} | {
        "advance_floor": config["advance_floor"]}
    for count, batch, failed in parallel(choose, jobs, args.workers, read(CATALOG), settings):
        branches += count
        choices.extend(batch)
        failures += failed
    selection = args.output / "choices.json"
    provenance = source | {str(path): digest(path) for path in (Path(__file__), BRIDGE, args.design, args.redraw_design)}
    save(selection, {"choices": choices, "simulation_branches": branches, "failures": failures, "inputs": provenance,
                     "elapsed": perf_counter() - started})
    signature = digest(selection)

    labels, _, inputs, _ = fold(args.labels, args.design, "held")
    selected = {(row["root"], row["actor"]): row for row in choices}
    scored, omitted, families = 0, 0, {}
    for item in labels:
        values = []
        for game in item["games"]:
            action = selected.get((item["root"], game["actor"]))
            outcome = np.zeros(2)
            if action is not None:
                frame = next((row for row in game["rows"] if row["round"] == action["round"]), None)
                if frame is None:
                    omitted += 1
                else:
                    key = _key(action["action"])
                    option = next(i for i, move in enumerate(frame["options"][1:]) if _key(move) == key)
                    outcome = frame["targets"][option]
                    scored += 1
            values.append(outcome)
        families.setdefault(item["cohort"], []).append(np.asarray(values).mean(0))
    effects = {}
    for family, values in [*families.items(), ("all", [value for group in families.values() for value in group])]:
        observed, prior = np.asarray(values).T
        effects[family] = {kind: {"gain": fmean(row), "ci95": mean_ci(list(row))}
                           for kind, row in zip(("observed", "prior", "mixed"), (observed, prior, (observed + prior) / 2), strict=True)}
    if digest(selection) != signature or scored + omitted != len(choices):
        raise ValueError("The labels failed to join the locked public-only selection")
    save(args.output / "report.json", {"selection_sha256": signature, "held_inputs": inputs, "scored": scored,
         "omitted": omitted, "effects": effects, "full_source_games": len(jobs) * 2, "api_attempts": 0,
         "scope": "development recheck using fresh rollout seeds on already registered held trajectory states"})
    print(branches, scored, omitted, effects, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("design", "redraw-design", "labels", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    run(parser.parse_args())
