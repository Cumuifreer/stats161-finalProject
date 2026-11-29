"""Capture actual frozen finalists and join both players' submitted actions offline."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .. import lab85, strength
from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..game import BATTLE
from ..research_ai85.providers import FLASH
from ..sim import SEATS
from . import battle_finalist_data
from .battle_finalists import finalize
from .reply_guard_matches import BASE_EVALUATE, snapshot
from .terminal_gate_audit import digest


OPPONENTS = (*battle_finalist_data.OPPONENTS, "pivot-pressure")
TURN_LIMIT = 5


class ActionLog:
    """Use the original two-request batch, even if a first choice removes its own view."""

    def __init__(self):
        self.pending = []
        self.round = 0
        self.trace = []

    def advance(self, command, result):
        if command == "choose":
            self.pending.pop(0)
        if command == "start" or not self.pending:
            self.round += 1
            self.pending = [view["seat"] for view in result.get("views", ())]

    def record(self, seat, decision, action):
        if not self.pending or seat != self.pending[0]:
            raise ValueError("The recorded request does not match the engine batch")
        if decision.phase == BATTLE:
            self.trace.append({"round": self.round, "seat": seat, "turn": decision.observation["turn"],
                               "action": action})


@contextmanager
def record_search(battle, action_log, captures):
    original_plan, original_score, original_call = battle._plan, battle._score, battle.worker.call
    recording = False
    worlds, passes = {}, []

    def call(command, **payload):
        answer = original_call(command, **payload)
        if recording and command == "prepare" and "world" in payload and "reason" not in answer:
            worlds[payload["world"]] = (payload, answer["views"])
        return answer

    def score(world, seat, actions, seeds, deadline, depth):
        values = original_score(world, seat, actions, seeds, deadline, depth)
        if recording and depth == 2 and values is not None:
            passes.append((world, actions, values))
        return values

    def plan(decision, seat, evidence, ranked, coarse):
        nonlocal recording
        turn = decision.observation["turn"]
        recording = turn <= TURN_LIMIT and not evidence["force_switch"]
        if not recording:
            return original_plan(decision, seat, evidence, ranked, coarse)
        worlds.clear()
        passes.clear()
        try:
            chosen = original_plan(decision, seat, evidence, ranked, coarse)
        finally:
            recording = False
        result = finalize(chosen, passes)
        if result is None:
            return chosen
        options, scores = result
        public = []
        for (number, replies, mass), _, _ in passes:
            setup, views = worlds[number]
            public.append({"setup": setup, "views": views, "replies": replies, "mass": mass})
        captures[action_log.round] = {"turn": turn, "options": options, "scores": scores.tolist(),
                                      "worlds": public, "legal_count": len(decision.actions)}
        return chosen

    with patch.multiple(battle, _plan=plan, _score=score), patch.object(battle.worker, "call", call):
        yield


def validate_game(result, trace, captures):
    if any(n and ("timeout" in key or key == "bank_forfeit") for totals in result["counts"].values()
           for key, n in totals.items()):
        raise RuntimeError("A source game hit a course clock")
    seats = {seat: sum(row["seat"] == seat for row in trace) for seat in SEATS}
    if seats != {seat: totals[BATTLE] for seat, totals in result["counts"].items()}:
        raise RuntimeError("An executed decision was lost from the complete trace")
    by_round = {(row["round"], row["seat"]): row for row in trace}
    if len(by_round) != len(trace):
        raise RuntimeError("Duplicate action for a seat in the same engine batch")
    actor = result["actor"]
    foe = next(seat for seat in SEATS if seat != actor)
    joined = []
    for round_no, frame in captures.items():
        own = by_round[round_no, actor]
        if own["action"] != frame["options"][0] or own["turn"] != frame["turn"]:
            raise RuntimeError("The recorded finalist was not the move executed")
        opponent = by_round.get((round_no, foe))
        if opponent is None:
            continue
        if own["turn"] != opponent["turn"]:
            raise RuntimeError("Players in a simultaneous batch have different turns")
        joined.append(frame | {"round": round_no, "observed_reply": opponent["action"]})
    return joined


def collect(roots, cards, args, spec):
    original_play, original_battle = lab85.play, strength.play_battle
    hashes = {}

    def capture(experiment, catalog, root, seat, enemy, foe, indexed, candidate):
        log, frames = ActionLog(), {}

        def route(engine, rosters, policies, seed, battle_seed, choose):
            command = engine.call

            def track(name, **payload):
                answer = command(name, **payload)
                log.advance(name, answer)
                return answer

            def select(player, decision, view):
                action = choose(player, decision, view)
                log.record(player, decision, action)
                return action

            with patch.object(engine, "call", track):
                return original_battle(engine, rosters, policies, seed, battle_seed, select)

        with patch.object(strength, "play_battle", route), record_search(candidate.battle, log, frames):
            result = original_play(experiment, catalog, root, seat, enemy, foe, indexed, candidate)
        result["trace"] = log.trace
        result["finalists"] = validate_game(result, log.trace, frames)
        return result

    with ExitStack() as stack:
        battle_finalist_data.opponent_patch(stack, args, cards)
        stack.enter_context(patch.object(lab85, "play", capture))
        for root in roots:
            pair, cpu = BASE_EVALUATE(root, cards, args.opponent, args, "frozen", spec)
            if {game["actor"] for game in pair} != set(SEATS):
                raise RuntimeError("A source block lacks a swapped seat")
            path = args.output / "pairs" / f"{root}.json"
            save(path, {"games": pair, "python_cpu_seconds": cpu})
            hashes[str(root)] = {"file": path.name, "sha256": digest(path),
                                "frames": sum(len(game["finalists"]) for game in pair)}
            print(args.opponent, root, hashes[str(root)]["frames"], "logged finalist menus", flush=True)
    return hashes


def lock(args, cards, spec):
    files = [Path(__file__), Path(battle_finalist_data.__file__), Path(strength.__file__)]
    result = snapshot(args, cards, spec, fixtures=args)
    if args.opponent == battle_finalist_data.champions_lab_opponent.SEARCH:
        result["external"] = battle_finalist_data.champions_lab_opponent.source_lock(
            args.lab_source, args.lab_runtime, args.quicksilver, args.ace_trainer, args.opponent)
    return result | {"capture_files": {str(path): digest(path) for path in files}}


def run(args):
    if args.output.exists() or min(args.pairs, args.workers) < 1:
        raise ValueError("Use a new capture directory and positive counts")
    args.opponents = [args.opponent]
    args.arms = ["frozen"]
    args.teacher = args.lineup = battle_finalist_data.DRAFT
    args.deepseek = FLASH
    cards, spec = read(CATALOG), read(battle_finalist_data.SPEC)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(pools) or any(
            not used_pools(cards, path).isdisjoint(pools.values()) for path in (Path("."), *args.prior_workspace)):
        raise ValueError("The capture requires unused development pools")
    frozen = lock(args, cards, spec)
    save(args.output / "registration.json", {"pools": pools, "opponent": args.opponent, "fold": args.fold,
         "frozen": frozen, "max_api_attempts": 0, "last_turn": TURN_LIMIT})
    files = {}
    start = perf_counter()
    for batch in parallel(collect, roots, args.workers, cards, args, spec):
        files.update(batch)
    if files.keys() != pools.keys() or lock(args, cards, spec) != frozen:
        raise RuntimeError("Some capture blocks are missing or the source changed")
    save(args.output / "completed.json", {"pools": pools, "files": files, "full_games": len(roots) * 2,
         "wall_seconds": perf_counter() - start, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("ace-trainer", "quicksilver", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    for option in ("abra-source", "parser-source", "parser-runtime", "lab-source", "lab-runtime"):
        parser.add_argument(f"--{option}", type=Path)
    for option in ("seed", "pairs", "workers"):
        parser.add_argument(f"--{option}", type=int, required=True)
    parser.add_argument("--opponent", choices=OPPONENTS, required=True)
    parser.add_argument("--fold", choices=("train", "held", "calibration"), required=True)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    run(args)
