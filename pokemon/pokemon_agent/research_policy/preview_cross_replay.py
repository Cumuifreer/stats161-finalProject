"""Replay the confirmation policy on known development interventions."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from ..combination_preview import preview_snapshot
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..game import ident
from ..lineup import index_cards
from ..preview_review85 import FullPreviewReview
from ..search85 import HypotheticalReplies
from ..sim import SEATS, Showdown
from ..tactics import load_card_profiles
from .preview_cross_check import ShowdownConfirmation
from .terminal_gate_audit import digest


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    cards = read(CATALOG)
    indexed = index_cards(cards)
    by_id = {card["card_id"]: card for card in cards}
    results = []
    start = perf_counter()
    locked = {str(path): digest(path) for path in (*args.reference, Path(__file__), Path(CATALOG),
              Path(__file__).with_name("preview_cross_check.py"))}
    with ExitStack() as stack:
        model = HypotheticalReplies(stack, args.ace_trainer, indexed)
        preview_engine = stack.enter_context(Showdown())
        rollout_engine = stack.enter_context(Showdown())
        confirmation = ShowdownConfirmation(FullPreviewReview(rollout_engine, model.models, indexed,
                                                             load_card_profiles(cards)))
        for reference in args.reference:
            matches = read(reference)["records"]
            for pool, opponents in matches["frozen"].items():
                for opponent, games in opponents.items():
                    native = {game["actor"]: game for game in matches["native-preview"][pool][opponent]}
                    for game in games:
                        seat = game["actor"]
                        after = native[seat]
                        if after["preview_selection"] is None:
                            continue
                        roster = {s: [by_id[card] for card in game["roster"][s]] for s in SEATS}
                        decision = preview_snapshot(roster, [432, 4, 40, 731], preview_engine)[seat]
                        forecast = {}
                        for action, _ in game["public_preview_forecast"]:
                            forecast.setdefault(frozenset(map(ident, action["bring"])), action)
                        began = perf_counter()
                        confirmation.clear()
                        verdict = confirmation(decision, decision.validate(game["lineups"][seat]),
                                               decision.validate(after["lineups"][seat]),
                                               list(forecast.values())[:4], began + 6.)
                        elapsed = perf_counter() - began
                        delta = int(after["winner"] == seat) - int(game["winner"] == seat)
                        results.append({"pool": pool, "opponent": opponent, "seat": seat, "verdict": verdict,
                                        "elapsed": elapsed, "simulated_native": after["preview_selection"],
                                        "actual_delta": delta, "confirmation": confirmation.result})
                        print(f"{pool} {opponent} {seat} {confirmation.result['status']} {elapsed:.2f}s", flush=True)
    if {str(path): digest(path) for path in map(Path, locked)} != locked:
        raise RuntimeError("A replay input changed")
    save(args.output, {"records": results, "wall_seconds": perf_counter() - start, "inputs": locked,
                       "reuse": "Known development interventions only", "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="append", type=Path, required=True)
    parser.add_argument("--ace-trainer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
