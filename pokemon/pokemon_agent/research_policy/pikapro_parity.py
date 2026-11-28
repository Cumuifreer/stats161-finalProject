"""Replay course decisions in the pinned Rust training engine and Showdown."""

import argparse
import json
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter

from ..blind85 import used_pools
from ..draft_last_pick import sample_game
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import PREVIEW, ident, make_decision
from ..policy import heuristic
from ..sim import FORMAT, SEATS, Showdown, _draft
from ..tactics import tactical


EVENTS = frozenset({"turn", "move", "switch", "drag", "faint", "-damage", "-heal", "-status",
                    "-curestatus", "-boost", "-unboost", "-weather", "-fieldstart", "-fieldend",
                    "-sidestart", "-sideend", "-terastallize"})
HP_EVENT_COLUMN = {"switch": 4, "drag": 4, "-damage": 3, "-heal": 3}
WHEEL = "74ae6918a8935e245bc44a4d15b3796fc5629e8524cf0e13ade038477930363c"
UPSTREAM = "0bfff72d3b6a15ce56a226655b8fce45a15d3016"


def pack_teams(rosters):
    command = """
const {Teams} = require('pokemon-showdown');
const {readFileSync} = require('node:fs');
const pools = JSON.parse(readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(pools.map(pair => pair.map(team => Teams.pack(team)))));
"""
    pairs = [[game[seat] for seat in SEATS] for game in rosters]
    process = subprocess.run(["node", "-e", command], input=json.dumps(pairs), text=True,
                             stdout=subprocess.PIPE, check=True, timeout=30)
    return json.loads(process.stdout)


def request_row(request):
    own = [(mon["details"].split(",", 1)[0], mon["condition"], mon["active"], tuple(mon["moves"]))
           for mon in request["side"]["pokemon"]]
    moves = [[(move["id"], move.get("pp"), bool(move.get("disabled"))) for move in (slot or {}).get("moves", ())]
             for slot in request.get("active", ())]
    return {"own": own, "moves": moves, "force_switch": list(request.get("forceSwitch", ())),
            "preview": bool(request.get("teamPreview"))}


def choice_text(request, action):
    names = {ident(mon["details"].split(",", 1)[0]): index
             for index, mon in enumerate(request["side"]["pokemon"], 1)}
    if action["type"] == "select_lineup":
        order = [*action["leads"], *(name for name in action["bring"] if name not in action["leads"])]
        return "team " + "".join(str(names[ident(name)]) for name in order)
    commands = []
    for index, option in enumerate((action["slot_0"], action["slot_1"])):
        if option["type"] == "pass":
            commands.append("pass")
        elif option["type"] == "switch":
            commands.append(f"switch {names[ident(option['species'])]}")
        else:
            moves = request["active"][index]["moves"]
            slot = next(i for i, move in enumerate(moves, 1) if move["id"] == option["move_id"])
            command = f"move {slot}"
            if option["target"]:
                command += f" {option['target']}"
            commands.append(command)
    return ", ".join(commands)


def event_rows(log):
    rows = []
    for line in log:
        fields = line.split("|")
        if not line.startswith("|") or fields[1] not in EVENTS:
            continue
        if (column := HP_EVENT_COLUMN.get(fields[1])) is not None:
            # Compare exact HP separately in each controlling player's request.
            # The Rust spectator feed and the course public feed format HP differently.
            fields[column] = " ".join(fields[column].split()[1:])
        rows.append("|".join(fields))
    return rows


def parity(pikapro, engine, root, rosters, teams, battle_seed):
    official = engine.call("start", format=FORMAT, seed=battle_seed, rosters=rosters,
                           proposal_seats=list(SEATS), search_seats=list(SEATS), proxy_seats=list(SEATS))
    native = pikapro.Battle("gen9vgc", teams, seed=battle_seed)
    rng = Random(f"pikapro-parity/{root}")
    steps = 0
    event_difference = None
    while not official["ended"] and steps < 350:
        for view in official["views"]:
            seat, phase = view["seat"], view["phase"]
            side = SEATS.index(seat)
            if native.over or not native.legal_actions(side):
                return {"root": root, "steps": steps, "failure": "pending seat", "seat": seat}
            ours = view["search"]["own_proxy"]["pivot"]["request"]
            theirs = json.loads(native.request_json(side))
            if event_difference is None:
                left = event_rows(view["search"]["protocol_log"])
                right = event_rows(native.log("spectator"))
                if left != right:
                    index, events = next((i, (a, b)) for i, (a, b) in
                                         enumerate(zip_longest(left, right)) if a != b)
                    event_difference = {"steps": steps, "event_index": index, "events": events}
            left, right = request_row(ours), request_row(theirs)
            if left != right:
                return {"root": root, "steps": steps, "failure": "player request", "seat": seat,
                        "request": {key: [left[key], right[key]] for key in left if left[key] != right[key]},
                        "first_public_log_difference": event_difference}
            decision = make_decision(phase, view["raw"], view["templates"], seat)
            action = tactical(decision) if phase == PREVIEW or rng.random() >= .32 else rng.choice(decision.actions)
            text = choice_text(ours, decision.validate(action))
            try:
                native.submit(side, text)
            except ValueError as error:
                return {"root": root, "steps": steps, "failure": "legal choice", "seat": seat,
                        "choice": text, "detail": str(error), "first_public_log_difference": event_difference}
            official = engine.call("choose", seat=seat, action=action)
            steps += 1
    winner = None if native.winner is None else SEATS[native.winner]
    return {"root": root, "steps": steps, "agreement": official["ended"] and native.over and
            official["winner"] == winner, "winners": [official["winner"], winner],
            "first_public_log_difference": event_difference}


def run(args):
    if args.output.exists() or args.pools < 1:
        raise ValueError("Use a new output directory and a positive pool count")
    source = args.source.resolve(strict=True)
    wheel = source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl"
    if sha256(wheel.read_bytes()).hexdigest() != WHEEL:
        raise ValueError("Expected the attested 0.2.0 Windows wheel")
    sys.path.insert(0, str(args.runtime.resolve(strict=True)))
    import pikapro

    if pikapro.__version__ != "0.2.0":
        raise ValueError("Expected Pikapro 0.2.0")
    cards = read(CATALOG)
    roots = range(args.seed, args.seed + args.pools)
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != args.pools or any(
        not used_pools(cards, workspace).isdisjoint(pools.values())
        for workspace in (Path("."), *args.prior_workspace)
    ):
        raise ValueError("Use distinct development pools")
    registrations = {"stage": "simulation parity, development only", "pools": pools,
                     "public_log_comparison": "selected events without HP; own HP checked in exact player request",
                     "source": UPSTREAM, "wheel_sha256": WHEEL,
                     "probe_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                     "showdown_package_sha256": sha256(Path("package-lock.json").read_bytes()).hexdigest()}
    save(args.output / "registration.json", registrations)
    scenarios = []
    for root in roots:
        pool, first, battle_seed = sample_game(cards, root)
        rosters = _draft(pool, first, lambda _, decision: heuristic(decision))
        scenarios.append((root, rosters, battle_seed))
    teams = pack_teams([row[1] for row in scenarios])
    started = perf_counter()
    with Showdown() as engine:
        rows = [parity(pikapro, engine, root, rosters, packed, seed)
                for (root, rosters, seed), packed in zip(scenarios, teams, strict=True)]
    result = {"pools": pools, "wall_seconds": perf_counter() - started, "records": rows,
              "complete_with_same_winner": sum(bool(row.get("agreement")) for row in rows),
              "complete_with_same_winner_and_no_detected_log_difference":
                  sum(bool(row.get("agreement") and not row["first_public_log_difference"]) for row in rows)}
    save(args.output / "report.json", result)
    print(f"Matching completed games {result['complete_with_same_winner']}/{len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pools", type=int, required=True)
    run(parser.parse_args())
