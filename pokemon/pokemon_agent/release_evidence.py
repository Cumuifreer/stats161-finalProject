"""Translate the Testing SDK's player-visible doubles packet to search evidence."""

from .game import ident
from .sim import SEATS


EVENTS = frozenset((
    "turn", "switch", "drag", "replace", "swap", "move", "cant", "faint", "-damage", "-heal", "-sethp",
    "-status", "-curestatus", "-cureteam", "-item", "-enditem", "-start", "-end", "-singleturn", "-singlemove",
    "detailschange", "-formechange", "-transform", "-terastallize", "-ability", "-endability",
    "upkeep", "-weather", "-fieldstart", "-fieldend", "-sidestart", "-sideend",
))
PRIVATE = frozenset(("debug", "showteam", "t:", "request", "error", "inactive", "inactiveoff"))


def public_protocol(raw):
    lines = raw.get("protocol_log")
    if not isinstance(lines, list):
        return []
    log = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not isinstance(line, str) or not line.startswith("|"):
            continue
        event = line.split("|", 2)[1]
        if event == "split":
            # The shared channel follows the seat-private one in Showdown.
            if index + 1 < len(lines):
                shared = lines[index + 1]
                if isinstance(shared, str) and shared.startswith("|") and shared.split("|", 2)[1] in EVENTS:
                    log.append(shared)
            index += 2
        elif event not in PRIVATE:
            log.append(line)
    return log


def own_seat(raw, position):
    seats = {key.split(":", 1)[0] for key in (raw.get("team") or {}) if isinstance(key, str) and ":" in key}
    if len(seats) == 1 and (seat := next(iter(seats))) in SEATS:
        return seat
    return SEATS[position] if type(position) is int and position in (0, 1) else None


def request_entry(seat, card, mon, name):
    condition = "100/100"
    if mon.get("fainted"):
        condition = "0 fnt"
    elif mon.get("max_hp") and type(mon.get("current_hp")) is int:
        condition = f"{mon['current_hp']}/{mon['max_hp']}"
    if status := mon.get("status"):
        if status not in ("fnt", "unknown"):
            condition += " " + ident(status)
    return {
        "ident": f"{seat}: {name}", "details": f"{card['species']}, L{card.get('level', 50)}",
        "condition": condition, "stats": mon.get("stats") or {}, "moves": list(map(ident, card["moves"])),
        "baseAbility": ident(card["ability"]), "ability": ident(mon.get("ability") or card["ability"]),
        "item": ident(mon.get("item", card["item"]) or ""),
    }


def battle_evidence(raw, templates, seat, preview, selected, indexed):
    log = public_protocol(raw)
    if not (log and seat in SEATS and preview and selected):
        return None
    events = [line for line in log if line.split("|", 2)[1] in EVENTS]
    if not any(line.startswith("|turn|") for line in events):
        return None
    slots = sorted(templates[0]["slots"], key=lambda row: row["slot"])
    force = raw.get("force_switch")
    if not isinstance(force, (tuple, list)) or len(force) != 2:
        force = [bool(slot.get("force_switch")) for slot in slots]

    brought = list(map(ident, selected["bring"]))
    names, active = {}, [None, None]
    for line in events:
        parts = line.split("|")
        if parts[1] in ("switch", "drag") and len(parts) >= 5 and parts[2].startswith((seat + "a: ", seat + "b: ")):
            species = ident(parts[3].split(",", 1)[0])
            names[species] = parts[2][5:]
            active[int(parts[2][2] == "b")] = species
    board = raw.get("active_pokemon") or [None, None]
    for slot, mon in enumerate(board):
        if mon and mon.get("species"):
            active[slot] = ident(mon["species"])
    team = raw.get("team") or []
    by_species = {ident(mon["species"]): mon for mon in (team.values() if isinstance(team, dict) else team)
                  if isinstance(mon, dict) and mon.get("species")}
    order = [*dict.fromkeys(mon for mon in active if mon in brought)]
    order.extend(mon for mon in brought if mon not in order)
    entries = [request_entry(seat, indexed[mon], by_species.get(mon, {}), names.get(mon, indexed[mon]["species"]))
               | {"active": mon in active} for mon in order]
    available = raw.get("available_moves") or [[], []]
    own_pp, moving = [], []
    for slot, moves in zip(slots, available, strict=True):
        legal = {opt["move_id"] for opt in slot["options"] if opt["type"] == "move"}
        table = {move["id"]: {"id": move["id"], "pp": move.get("current_pp", move.get("pp")),
                              "maxpp": move.get("max_pp", move.get("maxpp")), "target": move.get("target")}
                 for move in moves if "id" in move and move["id"] in legal}
        own_pp.append({name: move["pp"] for name, move in table.items() if type(move.get("pp")) is int})
        moving.append({"moves": list(table.values()), "trapped": not any(opt["type"] == "switch"
                                                                       for opt in slot["options"])})
    # Proposal experts see our own player request reconstructed from the actual legal menu.
    request = {"side": {"id": seat, "pokemon": entries}}
    request.update({"forceSwitch": list(force)} if any(force) else {"active": moving})
    initial = [request_entry(seat, indexed[mon["species"]], {}, indexed[mon["species"]]["species"])
               for mon in preview.observation["team"]]
    before = {"teamPreview": True, "side": {"id": seat, "pokemon": initial}}
    return {"events": events, "own_pp": own_pp, "force_switch": any(force), "protocol_log": log,
            "own_proxy": {"pivot": {"request": request, "preview_request": before}, "templates": templates}}
