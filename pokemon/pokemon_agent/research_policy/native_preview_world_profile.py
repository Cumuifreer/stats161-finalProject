"""Profile four and six public Preview worlds on a fixed legal action menu."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..combination_preview import preview_snapshot
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..lineup import index_cards
from ..planning_preview import diverse_deployments, publish_sets
from ..sim import SEATS, Showdown
from ..tactics import tactical_actions
from .native_preview_batch import simulate_menu
from .native_preview_search import MAX_SECONDS, NativePreviewReview, RolloutGrid, lineup_order, lock
from .preview_forecast_coverage import key, menu as hypothesis_menus
from .terminal_gate_audit import digest


def profile(review, rosters, menu, opposing, seed):
    start = perf_counter()
    deadline = start + MAX_SECONDS
    completed = 0
    try:
        grid = RolloutGrid(review, rosters, opposing, 1, 0, seed)
        values = simulate_menu(grid, menu, deadline)
        completed += int(np.isfinite(values).sum())
        # Exercise the same two-finalist confirmation budget for every profile.
        ranked = np.nan_to_num(values - values[:1], nan=0.).sum(axis=1)
        candidate = int(ranked[1:].argmax()) + 1
        grid = RolloutGrid(review, rosters, opposing, 3, 1, seed + 1)
        confirmed = simulate_menu(grid, [menu[0], menu[candidate]], deadline)
        completed += int(np.isfinite(confirmed).sum())
        status = "complete"
    except TimeoutError:
        status = "budget"
    return {"status": status, "terminal_branches": completed, "seconds": perf_counter() - start}


def run(args):
    if args.output.exists() or min(args.cases, args.threads) < 1 or len(set(args.device)) != len(args.device):
        raise ValueError("Use a fresh output, distinct devices, and positive case and thread counts")
    torch.set_num_threads(args.threads)
    cards = read(CATALOG)
    indexed = index_cards(cards)
    by_id = {card["card_id"]: card for card in cards}
    records = read(args.reference)["records"]["frozen"]
    focus = [(root, rival, game) for root, groups in sorted(records.items())
             for rival, game_set in sorted(groups.items()) for game in game_set][:args.cases]
    if len(focus) != args.cases:
        raise ValueError("Reference does not contain enough rosters")
    state = lock(args.source, "batch")
    modes = [(device, worlds) for device in args.device for worlds in (4, 6)]
    reviews = {device: NativePreviewReview(args.source, args.runtime, indexed, device, "batch")
               for device in args.device}
    rows = []
    with Showdown() as engine:
        for i, (root, rival, game) in enumerate(focus):
            rosters = {s: [by_id[c] for c in game["roster"][s]] for s in SEATS}
            seat = game["actor"]
            decision = preview_snapshot(rosters, [509, 27, 90, 28], engine)[seat]
            board = publish_sets(decision.observation, indexed)
            species = [tuple(mon["species"] for mon in board[key]) for key in ("team", "opponent_team")]
            slots = [{name: j for j, name in enumerate(group)} for group in species]
            legal = tactical_actions(decision)
            lead = game["lineups"][seat]
            options = diverse_deployments(legal, lead, 10)
            forecast = game["public_preview_forecast"]
            lookup = {key(action): action for action, _ in forecast}
            orders = hypothesis_menus(forecast)
            if len(orders["six_balanced"]) < 6 or len(options) < 2:
                raise ValueError("Reference has too few legal or forecast actions")
            outcomes = {}
            for j in range(len(modes)):
                device, worlds = modes[(i + j) % len(modes)]
                review = reviews[device]
                teams = [review.pack(group) for group in species]
                opposition = [lookup[entry] for entry in orders["four_distinct" if worlds == 4 else "six_balanced"]]
                own, foe = [[review.orders[lineup_order(action, position)] for action in menu]
                            for menu, position in zip((options, opposition), slots, strict=True)]
                outcomes[f"{device}-{worlds}"] = profile(review, teams, own, foe, 877341 + i)
            rows.append({"root": root, "rival": rival, "seat": seat, "outcomes": outcomes})
            print(root, rival, seat, {name: round(row["seconds"], 2) for name, row in outcomes.items()}, flush=True)
    summaries = {}
    for device, worlds in modes:
        name = f"{device}-{worlds}"
        values = [row["outcomes"][name] for row in rows]
        timings = [row["seconds"] for row in values]
        summaries[name] = {"complete": sum(row["status"] == "complete" for row in values),
                           "terminals": sum(row["terminal_branches"] for row in values),
                           "median_seconds": float(np.median(timings)), "p95_seconds": float(np.quantile(timings, .95))}
    if lock(args.source, "batch") != state:
        raise RuntimeError("A profiled policy or dependency changed")
    save(args.output, {"rows": rows, "summary": summaries, "threads": args.threads,
                       "reference_sha256": digest(args.reference), "profile_sha256": digest(Path(__file__)),
                       "policy_lock": state, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("reference", "source", "runtime", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), action="append", required=True)
    run(parser.parse_args())
