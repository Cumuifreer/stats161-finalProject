"""Resume registered development traces with individually durable seat pairs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from os import getpid
from pathlib import Path
from shutil import which
from time import perf_counter, time_ns

from ..draft_last_pick import sample_game
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, DRAFT, PREVIEW
from ..quicksilver80 import CLOCK_FAILURES
from ..sim import SEATS
from ..strength import summarize
from ..strength85 import FROZEN_PACKAGE, FrozenSearch
from . import search_trajectories
from .terminal_gate_audit import digest


def preflight(args, registration, cards):
    frozen, pools = registration["frozen"], registration["pools"]
    if (registration["max_api_attempts"] != 0 or frozen["blind"] is not False or frozen["arms"] != ["frozen"]
            or not frozen.get("training_observations")):
        raise ValueError("Expected a registered offline frozen development collection")
    args.opponents = frozen["opponents"]
    if "baseline70" in args.opponents:
        if which("node") is None or not (FROZEN_PACKAGE / "showdown.cjs").is_file():
            raise ValueError("Set POKEMON_FROZEN_BASELINE_PACKAGE to the preserved baseline before launching")
        # Node resolves Showdown from the archived bridge's location.
        with FrozenSearch() as simulator:
            simulator.call("configure", cards=cards)
    roots = list(map(int, pools))
    if not roots or len(set(pools.values())) != len(roots) or pools_for(cards, roots) != pools:
        raise ValueError("Registered card pools do not match the simulator")
    args.arms, args.pairs, args.workers = frozen["arms"], len(roots), frozen["workers"]
    args.deepseek, args.lineup = frozen["deepseek_model"], args.teacher
    candidate = frozen["candidate"]
    actual = search_trajectories.snapshot(args, cards, candidate)
    # The first run could not start the archived rival. Preserve every
    # original digest and add only the recovered bridge's files.
    added_bridge = {str(path): digest(path) for path in FROZEN_PACKAGE.glob("*.cjs")
                    if str(path) not in frozen["files"]}
    expected = frozen | {"files": frozen["files"] | added_bridge}
    if actual != expected:
        raise ValueError("Frozen candidate, fixture, or collection source differs from the original lock")
    return roots, candidate, registration | {"frozen": expected}


def validate_pair(cards, root, rival, payload):
    _, first, battle_seed = sample_game(cards, root)
    games = payload["games"]
    if len(games) != 2 or {game["actor"] for game in games} != set(SEATS):
        raise ValueError("Opposite seats are required")
    for game in games:
        if (game["opponent"] != rival or game["first"] != first or tuple(game["battle_seed"]) != tuple(battle_seed)
                or game["candidate_api"] or game.get("opponent_api")):
            raise ValueError("Game differs from the frozen offline pair")
        counts = game["counts"]
        trace = game["trace"]
        for seat in SEATS:
            stages = counts[seat]
            recorded = sum(row["seat"] == seat for row in trace)
            if (stages[DRAFT] != 6 or stages[PREVIEW] != 1 or recorded != stages[BATTLE] or not recorded
                    or any(stages.get(failure, 0) for failure in CLOCK_FAILURES)):
                raise ValueError("Missing stages, Battle actions, or clock failure")
    return games


def collect_pair(root, rival, args, cards, candidate, target):
    games, cpu = search_trajectories.evaluate(root, cards, rival, args, "frozen", candidate)
    result = {"games": games, "python_cpu": cpu}
    validate_pair(cards, root, rival, result)
    partial = target.with_name(f"{target.stem}.partial-{getpid()}")
    save(partial, result)
    partial.replace(target)
    return len(games[0]["trace"]) + len(games[1]["trace"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True, help="Directory of a terminated registered collection")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--ace-trainer", type=Path, required=True)
    cli.add_argument("--quicksilver", type=Path, required=True)
    cli.add_argument("--teacher", type=Path, default=Path("checkpoints/research-learn80/preview-outcome-v1"))
    cli.add_argument("--parallel", type=int, default=4)
    args = cli.parse_args()
    if args.output.resolve() == args.source.resolve() or args.parallel < 1:
        cli.error("Use a separate output and at least one worker")
    if (args.output / "matches.json").exists():
        cli.error("This collection already has a complete report")
    registration = read(args.source / "registration.json")
    cards = read(CATALOG)
    roots, candidate, effective = preflight(args, registration, cards)
    identity = {"source_registration_sha256": digest(args.source / "registration.json"),
                "runner_sha256": digest(Path(__file__)),
                "baseline70": {p.name: digest(p) for p in sorted(FROZEN_PACKAGE.glob("*.cjs"))}}
    lock = args.output / "execution.json"
    if lock.exists() and read(lock)["inputs"] != identity:
        raise ValueError("Recovery input or simulator bridge changed")
    output_registration = args.output / "registration.json"
    if output_registration.exists() and read(output_registration) != effective:
        raise ValueError("Recovered pool registration changed")
    if not output_registration.exists():
        save(output_registration, effective)
    if not lock.exists():
        save(lock, {"inputs": identity, "initial_worker_count": args.parallel})
    began = perf_counter()
    cells = [(root, rival, args.output / "batches" / f"{root}-{rival}-frozen.json")
             for root in roots for rival in args.opponents]
    tasks = []
    for root, rival, target in cells:
        prior = args.source / "batches" / target.name
        if target.is_file():
            validate_pair(cards, root, rival, read(target))
        elif prior.is_file():
            record = read(prior)
            validate_pair(cards, root, rival, record)
            save(target, record)
        else:
            tasks.append((root, rival, target))
    with ProcessPoolExecutor(max_workers=args.parallel, mp_context=get_context("spawn")) as executor:
        pending = {executor.submit(collect_pair, root, rival, args, cards, candidate, target): (root, rival)
                   for root, rival, target in tasks}
        errors = []
        for future in as_completed(pending):
            root, rival = pending[future]
            try:
                print(rival, root, future.result(), "recorded actions", flush=True)
            except Exception as error:
                errors.append((root, rival, type(error).__name__, str(error)))
                print(rival, root, type(error).__name__, str(error), flush=True)
    if errors:
        report = args.output / f"errors-{time_ns()}.json"
        save(report, {"pairs": errors})
        raise RuntimeError(f"{len(errors)} pairs still need recovery. Completed pairs are saved.")
    if search_trajectories.snapshot(args, cards, candidate) != effective["frozen"]:
        raise RuntimeError("The original collection lock changed during execution")
    results = {root: {} for root in roots}
    for root, rival, target in cells:
        results[root][rival] = validate_pair(cards, root, rival, read(target))
    report = {rival: summarize([row[rival] for row in results.values()]) for rival in args.opponents}
    save(args.output / "matches.json", {"pools": registration["pools"], "report": {"frozen": report},
         "records": {"frozen": results}, "final_session_wall_seconds": perf_counter() - began})


if __name__ == "__main__":
    main()
