"""Measure a sampled legal finalist under both actual full-game continuations."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
from random import Random
from time import perf_counter
from unittest.mock import patch

from .. import lab85, strength
from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, ident
from ..paired_store85 import publish_json
from ..pivot import PivotOpponent
from ..sim import SEATS, fingerprint
from . import battle_finalist_data as fixtures, battle_finalists
from .battle_finalist_audit import check_match
from .battle_precision_data import screen
from .live_finalist_capture import ActionLog, OPPONENTS, TURN_LIMIT
from .pikapro_league import shared_actions
from .pikapro_portable import machine_key, native, wheel
from .reply_guard_fixed_setup import BASE_EVALUATE, OpeningReplay, lock as fixed_lock
from .terminal_gate_audit import digest


ARMS = ["source", "replay-control", "replay-alternate"]


def method():
    return {
        "last_turn": TURN_LIMIT,
        "selection": "first qualifying menu, uniformly sample one of up to two legal search-supported alternates",
        "menu": "retain every eligible action and its public score, with the sampled rank and probability",
        "prefix": "both policies warmed on actual views, prefix and simultaneous opposing submission reproduced",
        "followup": "original live policies on their own views, simulator and RNG advance normally",
        "control": "replayed original action with identical opening, prefix and continuation mechanism",
    }


class MatchedTrace(ActionLog):
    def __init__(self):
        super().__init__()
        self.request_seats = ()

    def advance(self, command, result):
        before = self.round
        super().advance(command, result)
        if self.round != before:
            self.request_seats = tuple(self.pending)

    def record_view(self, seat, decision, view, action):
        self.record(seat, decision, action)
        if decision.phase == BATTLE:
            self.trace[-1]["request_hash"] = request_hash(view)


def request_hash(view):
    return fingerprint([view["raw"], view["templates"]])


@contextmanager
def trace_battle(log, prefix=None):
    play = strength.play_battle

    def route(engine, rosters, policies, root, battle_seed, choose):
        call = engine.call

        def advance(command, **payload):
            result = call(command, **payload)
            log.advance(command, result)
            return result

        def select(seat, decision, view):
            if prefix is not None and decision.phase == BATTLE:
                prefix.check_request(log.round, seat, view)
            action = choose(seat, decision, view)
            log.record_view(seat, decision, view, action)
            return action

        with patch.object(engine, "call", advance):
            return play(engine, rosters, policies, root, battle_seed, select)

    with patch.object(strength, "play_battle", route):
        yield


class PublicFinalist:
    def __init__(self, log):
        self.log = log
        self.target = None

    def accepts(self, turn):
        return self.target is None and turn <= TURN_LIMIT and len(self.log.request_seats) == 2

    def add(self, decision, seat, actions, scores, obs, indices, worlds):
        picks = screen(scores)
        if len(picks) < 2:
            return
        rng = Random(fingerprint(["real-terminal-pairs-v1", seat, decision.observation, actions]))
        choice = rng.choice(picks[1:])
        options = [decision.validate(actions[i]) for i in picks]
        rank = picks.index(choice)
        self.target = {"round": self.log.round, "turn": decision.observation["turn"], "obs": obs.tolist(),
                       "actions": [options[0], options[rank]],
                       "indices": [indices[0], indices[choice]], "search": scores[:, [0, choice]].tolist(),
                       "eligible_alternates": len(picks) - 1, "rank": rank, "propensity": 1 / (len(picks) - 1),
                       "menu": {"actions": options, "indices": [indices[i] for i in picks],
                                "search": scores[:, picks].tolist()}}


class Prefix:
    def __init__(self, source, alternate):
        self.actor = source["actor"]
        self.target = source["target"]
        self.rows = {}
        if self.target is not None:
            self.rows = {(row["round"], row["seat"]): row
                         for row in source["trace"] if row["round"] <= self.target["round"]}
        self.alternate = alternate and self.target is not None
        self.checked = set()

    def check_request(self, round_no, seat, view):
        if self.target is None or round_no > self.target["round"]:
            return
        key = (round_no, seat)
        row = self.rows.get(key)
        if row is None or key in self.checked or request_hash(view) != row["request_hash"]:
            raise ValueError("A branch departed from the recorded player request before the treatment")
        self.checked.add(key)

    def action(self, round_no, seat, decision, proposed):
        row = self.rows.get((round_no, seat))
        if row is None:
            return proposed
        if self.alternate and round_no == self.target["round"] and seat == self.actor:
            return decision.validate(self.target["actions"][1])
        return decision.validate(row["action"])

    def verify(self, log):
        if self.checked != self.rows.keys():
            raise ValueError("The branch omitted a registered prefix request")
        for row in log.trace:
            key = (row["round"], row["seat"])
            if key not in self.rows:
                continue
            expected = (self.target["actions"][1] if self.alternate and key == (self.target["round"], self.actor)
                        else self.rows[key]["action"])
            if row["action"] != expected:
                raise ValueError("A replayed action was not executed by Showdown")


class PrefixPolicy(OpeningReplay):
    def __init__(self, policy, picks, lineup, prefix, log, seat, forecast=None, agreement=None):
        super().__init__(policy, picks, lineup, forecast, agreement)
        self.prefix, self.log, self.seat = prefix, log, seat

    def _choose_with_public_history(self, decision, seat, evidence):
        action = super()._choose_with_public_history(decision, seat, evidence)
        if decision.phase == BATTLE:
            return self.prefix.action(self.log.round, seat, decision, action)
        return action

    def __call__(self, decision):
        action = super().__call__(decision)
        if decision.phase == BATTLE:
            return self.prefix.action(self.log.round, self.seat, decision, action)
        return action


def evaluate(root, cards, args, spec):
    original = lab85.play
    package, rl, _ = native(args.source, args.runtime)
    allowed = shared_actions(package.ActionSpace("gen9vgc"))
    indexed = {ident(card["species"]): card for card in cards}
    openings, sources = {}, {}

    def source(experiment, catalog, seed, seat, rival, foe, by_id, candidate):
        log = MatchedTrace()
        collector = PublicFinalist(log)
        with trace_battle(log), battle_finalists.attach(candidate.battle, rl, allowed, indexed, collector=collector):
            game = original(experiment, catalog, seed, seat, rival, foe, by_id, candidate)
        preview = candidate.preview
        openings[seat] = (deepcopy(preview.opposition_forecast),
                          deepcopy(getattr(preview.lead_prior, "agreement", None)))
        target = collector.target
        if target is not None:
            batch = [row for row in log.trace if row["round"] == target["round"]]
            if ({row["seat"] for row in batch} != set(SEATS) or
                    next(row for row in batch if row["seat"] == seat)["action"] != target["actions"][0]):
                raise ValueError("The source did not execute both simultaneous choices at the sampled menu")
        sources[seat] = game | {"trace": log.trace, "target": target}
        return sources[seat]

    def replay(experiment, catalog, seed, seat, rival, foe, by_id, candidate):
        anchor = sources[seat]
        prefix = Prefix(anchor, arm == "replay-alternate")
        log = MatchedTrace()
        other = next(player for player in SEATS if player != seat)
        actor = PrefixPolicy(candidate, anchor["roster"][seat], anchor["lineups"][seat], prefix, log, seat,
                             *openings[seat])
        defender = PrefixPolicy(foe, anchor["roster"][other], anchor["lineups"][other], prefix, log, other)
        with ExitStack() as stack:
            if isinstance(foe, PivotOpponent):
                setup, choose = foe.choose_setup, foe.choose

                def pivot_setup(decision):
                    setup(decision)
                    return defender(decision)

                def pivot_choose(decision, view):
                    return prefix.action(log.round, other, decision, choose(decision, view))

                stack.enter_context(patch.multiple(foe, choose_setup=pivot_setup, choose=pivot_choose))
            else:
                foe = defender
            stack.enter_context(trace_battle(log, prefix))
            game = original(experiment, catalog, seed, seat, rival, foe, by_id, actor)
        prefix.verify(log)
        return game | {"trace": log.trace}

    with ExitStack() as stack:
        fixtures.opponent_patch(stack, args, cards)
        with patch.object(lab85, "play", source):
            anchor, cpu = BASE_EVALUATE(root, cards, args.opponent, args, "frozen", spec)
        result = {"source": anchor}
        treatments = ARMS[1:] if root % 2 == 0 else reversed(ARMS[1:])
        with patch.object(lab85, "play", replay):
            for arm in treatments:
                pair, elapsed = BASE_EVALUATE(root, cards, args.opponent, args, "frozen", spec)
                cpu += elapsed
                result[arm] = pair
    for pair in result.values():
        if len(pair) != 2 or {game["actor"] for game in pair} != set(SEATS):
            raise ValueError("Both seats must complete every treatment")
        for game in pair:
            check_match(sources[game["actor"]], game)
            if game["candidate_api"]:
                raise ValueError("The matched study permits no remote provider")
    return {arm: result[arm] for arm in ARMS}, cpu


def lock(args, cards, spec):
    files = [args.design, *(Path(__file__).with_name(name + ".py") for name in (
        "real_terminal_pairs", "battle_finalist_data", "battle_finalists", "live_finalist_capture",
        "battle_precision_data", "pikapro_matches", "pikapro_parity", "pikapro_portable"))]
    return fixed_lock(args, cards, spec) | {"real_terminal_pairs": {
        "method": method(), "inputs": {str(path): digest(path) for path in files},
        "native_wheel_sha256": wheel(args.source, machine_key())["sha256"]}}


def run(args):
    design = read(args.design)
    panel = design["groups"][args.group]
    args.opponent = panel["opponent"]
    args.opponents, args.arms, args.deepseek = [args.opponent], ARMS, None
    args.teacher = args.lineup = fixtures.DRAFT
    args.checkpoint = args.opponent_checkpoint = args.position_model = None
    args.opening_world_screen = args.preview_reserves = args.native_preview = False
    args.pairs, args.workers = panel["pairs"], panel["workers"]
    output = args.design.parent / args.group
    batch_dir = output / "batches"
    if (output.exists() or min(args.pairs, args.workers) < 1 or args.opponent not in OPPONENTS
            or panel["fold"] not in ("smoke", "train", "held") or design["arms"] != ARMS
            or design["method"] != method() or design["api_attempts"]):
        raise ValueError("Use new pools and the registered actual-policy comparison")
    cards, spec = read(CATALOG), read(fixtures.SPEC)
    pools = pools_for(cards, range(panel["seed"], panel["seed"] + args.pairs))
    if (fingerprint(list(pools.values())) != panel["pool_order_sha256"] or
            any(not used_pools(cards, scope).isdisjoint(pools.values())
                for scope in (Path("."), Path("../../archive/registry"), *args.prior_workspace))):
        raise ValueError("The panel requires unused development pools")
    frozen = lock(args, cards, spec)
    save(output / "registration.json", {"pools": pools, "frozen": frozen, "max_api_attempts": 0, "panel": panel})
    batch_dir.mkdir()
    records = {arm: {} for arm in ARMS}
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        pending = {executor.submit(evaluate, int(root), cards, args, spec): root for root in pools}
        try:
            for done in as_completed(pending):
                root = pending[done]
                block, cpu = done.result()
                for arm, pair in block.items():
                    records[arm][root] = {args.opponent: pair}
                publish_json(batch_dir / f"{root}.json", block | {"python_cpu": cpu})
                targets = sum(game["target"] is not None for game in block["source"])
                print(f"{args.group} {root}: 6 full games, {targets} actual menus", flush=True)
        except BaseException:
            for task in pending:
                task.cancel()
            raise
    if lock(args, cards, spec) != frozen:
        raise RuntimeError("The registered actual-policy inputs changed")
    publish_json(output / "matches.json", {"pools": pools, "records": records, "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "ace-trainer", "quicksilver", "source", "runtime"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("abra-source", "parser-source", "parser-runtime", "lab-source", "lab-runtime"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--group", required=True)
    parser.add_argument("--prior-workspace", action="append", type=Path, default=[])
    run(parser.parse_args())
