"""Compare fixed public Quicksilver inputs under controlled local CPU contention."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import which
from statistics import median
import subprocess
import sys
from time import perf_counter

import psutil

from ..draft_last_pick import sample_game
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..game import BATTLE, PREVIEW, make_decision
from ..quicksilver import get_translator
from ..sim import FORMAT, SEATS, Showdown, fingerprint
from .first_turn_crossover import game_rosters
from .real_terminal_pairs import request_hash
from .terminal_gate_audit import digest


SOURCE = Path("benchmark_results/policy-lab/real-terminal-pairs-v60")
GROUP = "held-quicksilver"
BOARD_LIMIT = 8
ENGINE = "pokemon/sim/engine.js"
CLOCK = {"decision_seconds_left": 50., "bank_seconds_left": 420.}


def cases_from_game(engine, seed, game, cards, simsearch, pool, translator):
    indexed = {card["card_id"]: card for card in cards}
    rosters = game_rosters(indexed, game)
    draft, first, showdown_seed = sample_game(cards, int(seed))
    if first != game["first"] or list(showdown_seed) != game["battle_seed"]:
        raise ValueError("The source opening does not match its pool root")
    if not {card["card_id"] for side in rosters.values() for card in side} <= {card["card_id"] for card in draft}:
        raise ValueError("The replayed roster does not belong to the recorded draft pool")
    seat = next(side for side in SEATS if side != game["actor"])
    # The benchmark bridge hashes its default JSON encoding for the public session ID.
    tag = f"local-public-{sha256(json.dumps([rosters['p1'], rosters['p2']], sort_keys=True).encode()).hexdigest()[:16]}"
    reply = engine.call("start", format=FORMAT, rosters=rosters, seed=game["battle_seed"], pivot_seat=seat)
    inputs = iter(game["trace"])
    positions, version = [], 0
    for _ in range(len(game["trace"]) + 2):
        if reply["ended"]:
            break
        for view in reply["views"]:
            own, phase = view["seat"], view["phase"]
            decision = make_decision(phase, view["raw"], view["templates"], own)
            if phase == PREVIEW:
                action = game["lineups"][own]
            elif phase == BATTLE:
                source = next(inputs)
                turn = decision.observation["turn"]
                if (own, turn, request_hash(view)) != (source["seat"], source["turn"], source["request_hash"]):
                    raise RuntimeError("Archived Battle request drifted")
                if own == seat:
                    version += 1
                    request = view["pivot"]["request"]
                    if len(positions) < 2 and turn <= 5 and not any(request.get("forceSwitch", ())):
                        public = view["pivot"]["protocol_log"]
                        if any(line.startswith("|request|") for line in public):
                            raise RuntimeError("Battle history includes a private request")
                        display = {"battle_tag": tag, "logs": {seat: public}, "sides": {seat: {
                            "request": request, "preview_request": view["pivot"]["preview_request"],
                        }, game["actor"]: {}}}
                        replayed = translator.battle_state(tag, display, seat, version, clock=CLOCK)
                        observation = replayed.raw["observation"]
                        observation["can_tera"] = [False, False]
                        public_cards = pool.merge(pool.load_pool(), draft)
                        actual = simsearch.build_state(observation, public_cards)
                        if actual is not None:
                            template = replayed.legal_actions[0].input["action"]
                            for slot, menu in zip(template["slots"], view["templates"][0]["slots"], strict=True):
                                slot["options"] = menu["options"]
                            positions.append({"id": f"{seed}/{seat}/{version}", "turn": turn, "state": actual,
                                              "budget_ms": 8000 if turn == 1 else 6000,
                                              "template": template, "legal": decision.actions})
                action = source["action"]
            else:
                raise ValueError("Unexpected phase while replaying the archived Battle")
            reply = engine.call("choose", seat=own, action=decision.validate(action))
    if not reply["ended"] or reply["winner"] != game["winner"] or next(inputs, None) is not None:
        raise RuntimeError("The archived game did not replay to the same terminal outcome")
    if len(positions) != 2:
        raise RuntimeError("The registered replay must provide two reconstructable positions in the first five turns")
    return positions


def legal_choice(simsearch, case, result):
    for rank, candidate in enumerate(result["ranked"][:3], 1):
        action = simsearch.to_action(candidate, case["template"])
        if action is None:
            continue
        for slot in ("slot_0", "slot_1"):
            if action[slot]["type"] == "move":
                action[slot].setdefault("target", 0)
        if action in case["legal"]:
            return action, rank
    return None, None


def summarize(simsearch, case, response):
    if response["id"] != case["id"] or len(response["runs"]) != 7:
        raise RuntimeError("The worker omitted a scheduled comparison")
    runs = response["runs"]
    for row in runs:
        result = row["result"]
        row["legal_action"], row["legal_rank"] = legal_choice(simsearch, case, result)
        row["ranked_sha256"] = fingerprint(result["ranked"])
        row["rollouts"] = result["rollouts"]
        row["attempts"] = result["attempts"]
        row["rounds"] = result["rounds"]
        row["wall_ms"] = result["ms"]
        del row["result"]
    wall, fixed = runs[:4], runs[4:]
    if sum(row["busy"] for row in wall) != 2:
        raise RuntimeError("The wall comparisons must balance the two load conditions")
    match = [row for row in wall if row["attempts"] in {fixed[0]["cap"], fixed[2]["cap"]}]
    fixed_quiet = {row["cap"]: row for row in fixed if not row["busy"]}
    return {
        "id": case["id"], "turn": case["turn"], "runs": runs,
        "wall_legal_choices": len({fingerprint(row["legal_action"]) for row in wall}),
        "quiet_attempts_median": median(row["attempts"] for row in wall if not row["busy"]),
        "busy_attempts_median": median(row["attempts"] for row in wall if row["busy"]),
        "fixed_caps_reached": all(row["attempts"] == row["cap"] for row in fixed),
        "fixed_minimum_rank_agrees": fixed[0]["ranked_sha256"] == fixed[1]["ranked_sha256"],
        "fixed_extremes_change_action": fixed[0]["legal_action"] != fixed[2]["legal_action"],
        "wall_replays": len(match),
        "exact_work_count_rank_replays": sum(row["ranked_sha256"] == fixed_quiet[row["attempts"]]["ranked_sha256"]
                                             for row in match),
        "exact_work_count_legal_replays": sum(row["legal_action"] == fixed_quiet[row["attempts"]]["legal_action"]
                                              for row in match),
    }


def run(args):
    if args.output.exists():
        raise ValueError("Use a fresh output directory")
    group = SOURCE / GROUP
    source = group / "matches.json"
    audit = read(SOURCE / "audit.json")
    if audit["inputs"][source.as_posix()] != digest(source):
        raise ValueError("The source differs from the v60 audit")
    registration = group / "registration.json"
    if audit["inputs"][registration.as_posix()] != digest(registration):
        raise ValueError("The source registration differs from the v60 audit")
    expected = read(registration)["frozen"]["quicksilver"]
    public_fixture = args.quicksilver.resolve()
    dependency = "pokemon/sim/node_modules/@pkmn/sim/package.json"
    files = {name: digest(public_fixture / name) for name in
             (ENGINE, "pokemon/simsearch.py", "pokemon/pool.py", dependency, "pokemon/sim/package-lock.json")}
    checked = (ENGINE, "pokemon/simsearch.py", "pokemon/pool.py", "pokemon/pool.json")
    files["pokemon/pool.json"] = digest(public_fixture / "pokemon/pool.json")
    if any(files[name] != expected[name] for name in checked):
        raise ValueError("The public policy fixture differs from the v60 registration")
    translator = get_translator(args.ace.resolve())
    sys.path.insert(0, str(public_fixture))
    from pokemon import pool, simsearch

    records, cards = read(source), read(CATALOG)
    roots = sorted(records["pools"], key=int)[:2]
    cases = []
    with Showdown() as engine:
        for root in roots:
            for game in records["records"]["source"][root]["quicksilver-public"]:
                cases.extend(cases_from_game(engine, root, game, cards, simsearch, pool, translator))
    if len(cases) != BOARD_LIMIT:
        raise ValueError("The diagnostic accepts exactly eight positions")
    node = which("node")
    if node is None:
        raise RuntimeError("The pinned engine requires Node")
    worker = Path(__file__).with_suffix(".cjs").resolve()
    core = psutil.Process().cpu_affinity()[0]
    save(args.output / "design.json", {"cases": [row["id"] for row in cases], "roots": roots,
         "source_sha256": digest(source), "catalog_sha256": digest(CATALOG), "worker_sha256": digest(worker),
         "public_fixture_sha256": files, "own_roster_and_revealed_opponent_only": True, "logical_processor": core,
         "scope": "archived public-state Battle decisions; two quiet and two contended wall runs for each input",
         "api_attempts": 0, "new_full_games": 0})
    save(args.output / "public-cases.json", cases)
    started = perf_counter()
    env = {name: os.environ[name] for name in ("PATH", "SystemRoot", "TEMP", "TMP") if name in os.environ}
    command = [node, str(worker), str(public_fixture / ENGINE)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                          env=env, cwd=args.output.resolve()) as process:
        try:
            psutil.Process(process.pid).cpu_affinity([core])
            payload = "".join(json.dumps({k: row[k] for k in ("id", "state", "budget_ms")} | {"reverse": i % 2 == 1}) + "\n"
                              for i, row in enumerate(cases))
            stdout, _ = process.communicate(payload, timeout=540)
        except BaseException:
            process.kill()
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(f"Diagnostic worker exited {process.returncode}")
    observations = [json.loads(line) for line in stdout.splitlines()]
    save(args.output / "worker-results.json", observations)
    compiled = [summarize(simsearch, case, result) for case, result in zip(cases, observations, strict=True)]
    save(args.output / "report.json", {"cases": compiled, "public_cases_sha256": digest(args.output / "public-cases.json"),
         "nominal_wall_searches": BOARD_LIMIT * 4, "work_count_searches": BOARD_LIMIT * 3,
         "archived_games_replayed": 4, "new_full_games": 0, "api_attempts": 0,
         "diagnostic_wall_seconds": perf_counter()-started})
    for row in compiled:
        print(row["id"], row["quiet_attempts_median"], row["busy_attempts_median"], row["wall_legal_choices"],
              row["fixed_minimum_rank_agrees"], row["fixed_extremes_change_action"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ace", "quicksilver", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    run(parser.parse_args())
