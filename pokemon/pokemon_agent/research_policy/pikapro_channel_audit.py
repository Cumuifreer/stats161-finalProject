"""Check that converting an unplayed proposal cannot change later policy inputs."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..game import PREVIEW, ident, make_decision
from ..sim import FORMAT, SEATS, Showdown
from .pikapro_imitation import compile_choice, native_runtime
from .pikapro_matches import VisibleChannel
from .pikapro_parity import WHEEL
from .pikapro_selfplay import shared_actions
from .terminal_replay import development_games


def verify(engine, pikapro, rl, game, cards, index, tally):
    space = pikapro.ActionSpace("gen9vgc")
    allowed = shared_actions(space)
    controls = {seat: (VisibleChannel(rl, index), VisibleChannel(rl, index)) for seat in SEATS}
    trace = iter(game["trace"])
    reply = engine.call("start", format=FORMAT, seed=game["battle_seed"],
                        rosters={seat: [cards[name] for name in game["roster"][seat]] for seat in SEATS},
                        search_seats=list(SEATS), proposal_seats=list(SEATS), proxy_seats=list(SEATS))
    for _ in range(500):
        if reply["ended"]:
            break
        for view in reply["views"]:
            seat = view["seat"]
            decision = make_decision(view["phase"], view["raw"], view["templates"], seat)
            display, pure = controls[seat]
            request = display.receive(decision, seat, view["search"])
            pure.receive(decision, seat, view["search"])
            difference = (not np.array_equal(display.session.obs, pure.session.obs)
                          or not np.array_equal(display.session.mask, pure.session.mask))
            tally["input_drifts"] += int(difference)
            tally["compared"] += 1
            if decision.phase == PREVIEW:
                action = game["lineups"][seat]
            else:
                row = next(trace)
                assert (row["seat"], row["turn"]) == (seat, decision.observation["turn"])
                action = row["action"]
                try:
                    actual = compile_choice(pikapro, space, display.session, request, action)
                except (ValueError, KeyError, StopIteration):
                    actual = None
                    tally["unmapped_recorded"] += 1
                if actual is not None and display.session.needs_action:
                    options = allowed[display.session.mask[allowed]]
                    alternate = next((int(i) for i in options if i != actual), None)
                    if alternate is not None:
                        display.session.choice([alternate])
                        tally["unplayed_choices"] += 1
            reply = engine.call("choose", seat=seat, action=decision.validate(action))
    if not reply["ended"] or reply["winner"] != game["winner"] or next(trace, None) is not None:
        raise RuntimeError("The archived full match did not replay")
    tally["games"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--trace", type=Path, action="append", required=True)
    args = parser.parse_args()
    cards = read(CATALOG)
    by_id = {card["card_id"]: card for card in cards}
    by_species = {ident(card["species"]): card for card in cards}
    games, locks, _ = development_games(args.trace, cards)
    pikapro, rl = native_runtime(args)
    tally = Counter()
    with Showdown() as engine:
        for _, _, _, _, game in games:
            verify(engine, pikapro, rl, game, by_id, by_species, tally)
    fields = {"audit": dict(tally), "inputs": locks, "wheel_sha256": WHEEL,
              "audit_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    save(args.output, fields)
    print(dict(tally), flush=True)
    if tally["input_drifts"]:
        raise RuntimeError("Converting unplayed proposals changed a later policy input")


if __name__ == "__main__":
    main()
