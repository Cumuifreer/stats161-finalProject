"""Mechanical move eligibility inferred from the public battle transcript."""

from .game import ident


# These messages name the Pokémon whose move attempt reached Showdown's action handler.
CANT_ATTEMPT = {"flinch", "slp", "par", "frz", "recharge", "nopp", "move: Taunt", "Disable", "move: Throat Chop"}


def fake_out_readiness(active, seat, events):
    """Return a known readiness for each publicly identified active Pokémon."""
    occupants = {}
    attempted = set()
    uncertain = set()
    for line in events:
        _, kind, actor, detail, *tags = (line.split("|") + ["", "", "", ""])
        if not actor.startswith((seat + "a: ", seat + "b: ")):
            continue
        slot = int(actor[2] == "b")
        if kind in {"switch", "drag"}:
            occupants[slot] = (actor, ident(detail.split(",", 1)[0]))
            attempted.discard(slot)
            uncertain.discard(slot)
        elif kind in {"swap", "replace", "detailschange", "-transform", "-formechange"}:
            occupants.pop(slot, None)
            attempted.discard(slot)
            uncertain.discard(slot)
        elif occupants.get(slot, (None, None))[0] == actor:
            if (kind == "move" and not any(tag.startswith("[from]") for tag in tags[1:])
                    or kind == "cant" and detail in CANT_ATTEMPT):
                attempted.add(slot)
            elif kind in {"move", "cant"}:
                uncertain.add(slot)
    readiness = []
    for slot, mon in enumerate(active):
        occupant = occupants.get(slot)
        if not occupant or not mon or mon.get("species") != occupant[1]:
            readiness.append(None)
        else:
            readiness.append(False if slot in attempted else None if slot in uncertain else True)
    return tuple(readiness)


def spent_fake_out_slots(decision, seat, events):
    if seat not in ("p1", "p2") or not any("fakeout" in moves for moves in decision.move_info):
        return ()
    return tuple(slot for slot, ready in enumerate(fake_out_readiness(decision.observation["active"], seat, events))
                 if ready is False and "fakeout" in decision.move_info[slot])
