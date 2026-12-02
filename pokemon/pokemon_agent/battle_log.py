"""Render player-visible decisions and Showdown events in the console."""

from .game import BATTLE, DRAFT, PREVIEW


FAILED_EFFECTS = frozenset({"-fail", "-miss", "-immune", "-nothing", "-notarget", "cant"})


def actor_name(actor):
    return " ".join(actor.split(": ", 1))


def pokemon_status(mon, *, bar=False):
    if not mon:
        return "—"
    parts = [mon.get("species", "unknown")]
    if isinstance(hp := mon.get("hp"), (float, int)):
        parts.append(f"{hp:.0%}")
    if status := mon.get("status"):
        parts.append(status.upper())
    parts.extend(f"{stat}{stage:+d}" for stat, stage in (mon.get("boosts") or {}).items()
                 if type(stage) is int and stage)
    if bar and isinstance(hp, (float, int)):
        filled = max(1 if hp > 0 else 0, min(5, round(hp * 5)))
        parts.append("▰" * filled + "▱" * (5 - filled))
    return " ".join(parts)


def action_text(action, board):
    if not action:
        return "No action submitted"
    choices = []
    for slot, mon in enumerate(board.get("active", (None, None))):
        atom = action.get(f"slot_{slot}", {})
        name = (mon or {}).get("species", f"slot {slot + 1}")
        if atom.get("type") == "switch":
            choices.append(f"{name} → switch to {atom['species']}")
        elif atom.get("type") == "move":
            target = atom.get("target", 0)
            targets = board.get("opponents" if target > 0 else "active", ())
            label = ""
            if target:
                index = abs(target) - 1
                side = "foe" if target > 0 else "ally"
                defender = (targets[index] or {}).get("species") if index < len(targets) else None
                label = f" → {side} {defender or index + 1}"
            choices.append(f"{name} {atom['move_id']}{label}")
    return "  |  ".join(choices) or "Pass"


def event_text(line):
    if not line.startswith("|"):
        return None
    _, kind, actor, detail, extra, *modifiers = line.split("|") + [""] * 4
    name = actor_name(actor)
    if kind == "move":
        suffix = f" → {actor_name(extra)}" if extra.startswith(("p1", "p2")) else ""
        return f"{name} used {detail}{suffix}"
    if kind in {"switch", "drag"}:
        return f"{name} entered ({extra})"
    if kind in {"-damage", "-heal", "-sethp"}:
        source = next((part.removeprefix("[from] ") for part in (extra, *modifiers)
                       if part.startswith("[from] ")), "")
        cause = f" from {source}" if source else ""
        return f"{name} HP {detail}{cause}"
    if kind == "-crit":
        return f"Critical hit on {name}"
    if kind == "-hitcount":
        return f"{name} hit {detail} times"
    if kind in {"-boost", "-unboost"}:
        return f"{name} {detail} {'+' if kind == '-boost' else '−'}{extra}"
    if kind in {"-fail", "-miss", "-immune", "-nothing", "-notarget", "cant", "faint"}:
        labels = {"-fail": "failed", "-miss": "missed", "-immune": "immune", "-nothing": "no effect",
                  "-notarget": "no target", "cant": "could not act", "faint": "fainted"}
        return " ".join(part for part in (name, labels[kind], actor_name(detail), extra) if part)
    if kind == "-hint":
        return actor
    if kind == "-activate" and detail in {"move: Protect", "move: Wide Guard", "move: Quick Guard", "move: Substitute"}:
        return f"{name} blocked with {detail.removeprefix('move: ')}"
    if kind == "-activate" and detail.startswith(("item: ", "ability: ")):
        return " ".join(part for part in (name, "activated", detail, extra) if part)
    if kind in {"-status", "-curestatus", "-ability", "-item", "-enditem", "-start", "-end", "-singleturn"}:
        return " ".join(part for part in (name, kind[1:], detail) if part)
    if kind in {"-weather", "-fieldstart", "-fieldend", "-sidestart", "-sideend"} and "[upkeep]" not in line:
        return " ".join(part for part in (kind[1:], name, detail) if part)
    if kind in {"win", "tie"}:
        return f"Winner {name}" if kind == "win" else "Draw"
    return None


def log_lines(row, match, turn):
    """Return compact display rows and the protocol turn for this match stream."""
    prefix = f"[{match}]"
    lines = []
    effects = []
    highlighted = False

    def flush():
        if effects:
            label = f"T{turn}" if turn else "Opening"
            if highlighted:
                lines.append(("yellow", f"{prefix} {label} Failed or blocked   " + " · ".join(effects)))
            else:
                lines.append(("dim", f"{prefix} {label} resolved   " + " · ".join(effects)))
            effects.clear()

    for event in row.get("events", ()):
        if event.startswith("|turn|"):
            flush()
            turn = event.split("|")[2]
            highlighted = False
        elif detail := event_text(event):
            kind = event.split("|", 2)[1]
            emphasis = kind in FAILED_EFFECTS or (highlighted and kind == "-hint")
            if emphasis != highlighted:
                flush()
                highlighted = emphasis
            effects.append(detail)
    flush()

    kind = row.get("kind")
    if kind == "start":
        lines.append(("bold cyan", f"{prefix} Match started   Champion {row['actor']} · first draft {row['first']}"))
    if kind == "end":
        result = f"winner {row['winner']}" if row.get("winner") else "draw"
        lines.append(("bold cyan", f"{prefix} Match complete   {result}"))
    if row.get("accepted") is False:
        lines.append(("yellow", f"{prefix} Submission rejected   {row.get('error_code') or row.get('decision_phase', '')}"))
    decision = row.get("decision") or {}
    board = decision.get("observation") or {}
    phase, action = decision.get("phase"), row.get("action")
    seat = row.get("seat") or "seat"
    if phase == DRAFT and action:
        lines.append(("dim", f"{prefix} {seat} Draft {board.get('pick')}   {action['card_id']}"))
    if phase == PREVIEW and action:
        reserves = [name for name in action["bring"] if name not in action["leads"]]
        lineup = f"Lead {' / '.join(action['leads'])} · back {' / '.join(reserves)}"
        lines.append(("cyan", f"{prefix} {seat} Preview   {lineup}"))
        lead_mass = {}
        for choice, weight in (row.get("forecast") or {}).get("forecast", ()):
            pair = tuple(sorted(choice["leads"]))
            lead_mass[pair] = lead_mass.get(pair, 0.) + weight
        if lead_mass:
            leading = sorted(lead_mass, key=lead_mass.get, reverse=True)[:2]
            forecast = " · ".join(f"{' / '.join(pair)} {lead_mass[pair]:.0%}" for pair in leading)
            lines.append(("dim", f"{prefix} {seat} Opponent lead forecast   {forecast}"))
    if phase == BATTLE:
        label = f"{prefix} T{board.get('turn', '?')} {seat}"
        ours = " / ".join(pokemon_status(mon, bar=True) for mon in board.get("active", ()))
        foes = " / ".join(pokemon_status(mon, bar=True) for mon in board.get("opponents", ()))
        reserves = " / ".join(pokemon_status(dict(mon, species=name)) for name, mon in (board.get("reserves") or {}).items())
        field = [*board.get("weather", ()), *board.get("fields", ())]
        field.extend(f"{side} {value}" for side, key in (("own", "side_conditions"), ("foe", "opponent_side_conditions"))
                     for value in board.get(key, ()))
        board_text = f"{ours}  vs  {foes}"
        if reserves:
            board_text += f"   |   Back {reserves}"
        if field:
            board_text += "   |   " + ", ".join(field)
        lines.append(("bold cyan", f"{label}   {board_text}"))
        elapsed = row.get("decision_ms")
        timing = f" · {elapsed:.0f} ms" if isinstance(elapsed, (int, float)) else ""
        path = row.get("decision_path") or {}
        reason = path.get("search_reason")
        if (search := path.get("search_action")) and not reason:
            origin = "Search" if row.get("source", "").startswith("showdown") else "Joint"
            review = path.get("review", "not requested")
            adviser = path.get("review_model", "DeepSeek")
            lines.append(("cyan", f"{label} {origin}   {action_text(search, board)} · {adviser} {review}"))
        forced = reason == "forced replacement" or any(
            (not mon or mon.get("fainted") or mon.get("hp") == 0)
            and (action or {}).get(f"slot_{slot}", {}).get("type") == "switch"
            for slot, mon in enumerate(board.get("active", ()))
        )
        choice_label = "Forced replacement" if forced else "Selected"
        source = row.get("source") or ""
        if reason and reason != "forced replacement":
            source += f" · {reason}"
        lines.append(("", f"{label} {choice_label}   {action_text(action, board)}   · {source}{timing}"))
        if replacement := path.get("replacement_review"):
            status = replacement["status"]
            if status == "evaluated":
                status = (f"changed from {action_text(search, board)}" if replacement["selected"] else "kept choice")
            lines.append(("dim", f"{label} Replacement review   {status}"))
        if proposed := row.get("proposed"):
            lines.append(("yellow", f"{label} Before {row.get('anomaly') or 'substitution'}   {action_text(proposed, board)}"))
        if check := path.get("paired_review"):
            outcome = check["result"]
            lines.append(("green" if outcome == "changed" else "dim",
                          f"{label} Paired review   {check['mode']} · {outcome}"))
        if slots := path.get("spent_fake_out_slots"):
            names = [(board["active"][slot] or {}).get("species", f"slot {slot + 1}") for slot in slots]
            detail = " · ".join(names)
            if removed := path.get("legal", 0) - path.get("eligible", 0):
                detail += f" · {removed} candidates excluded"
            selected = any((action or {}).get(f"slot_{slot}", {}).get("move_id") == "fakeout" for slot in slots)
            lines.append(("bold yellow" if selected else "dim", f"{label} Fake Out spent   {detail}"))
        sleepers = {(mon["species"], mon["attempts"], mon["min"], mon["max"])
                    for world in path.get("sleep_worlds", ()) for mon in world["status"]}
        if sleepers:
            counters = " · ".join(f"{name} {low}–{high} left after {attempts} sleeping attempts"
                                  for name, attempts, low, high in sorted(sleepers))
            lines.append(("dim", f"{label} Possible sleep counts   {counters}"))

    if row.get("api"):
        models = []
        for call in row["api"]:
            if call.get("accepted") or call.get("eligible"):
                outcome = "changed choice" if call.get("changed") else (
                    "reordered forecast" if call.get("reordered") else "accepted · kept choice/order")
            else:
                outcome = call.get("outcome", "unavailable")
                if outcome == "response":
                    outcome = "advice unused"
            models.append(f"{call.get('model_requested', 'model')} {outcome}")
            if call.get("replayed"):
                models[-1] += " · replayed"
            if previous := call.get("previous_action"):
                models[-1] += f" · previous {action_text(previous, board)}"
        lines.append(("magenta", f"{prefix} {seat} Model   " + " · ".join(models)))
    notes = [f"{key} ×{count}" for key, count in row.get("battle_notes", {}).items()]
    source = row.get("source") or ""
    notes.extend(value for value in (row.get("anomaly"), source if source.endswith("_fallback") else None) if value)
    if notes:
        lines.append(("yellow", f"{prefix} {seat}   " + " · ".join(notes)))
    return lines, turn
