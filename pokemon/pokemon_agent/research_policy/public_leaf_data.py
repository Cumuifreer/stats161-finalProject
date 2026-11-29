"""Trainable terminal labels from the same public search leaves used in play."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from gzip import open as gzip_open
import json
from pathlib import Path
from random import Random
import subprocess
from time import perf_counter

from ..battle_value import opponent
from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..game import DRAFT, PREVIEW, make_decision
from ..joint import JointPolicy
from ..lab85 import MODELS
from ..planning_bench import configure_worker
from ..public_planning import PublicPlanner, _diverse, _ordered, _reply_distribution
from ..reply_lineup import ReplyLineup
from ..search import _key
from ..sim import FORMAT, SEATS, Showdown, play_game
from ..tactics import load_card_profiles, tactical_actions
from . import champions_lab_opponent, ezpe_opponent, external_matches
from .champteams_opponent import ArenaEngine, load_observer
from .terminal_gate_audit import digest


BRIDGE = Path(__file__).with_name("public_leaf_worker.cjs")
WINDOWS = ((1, 2), (3, 5), (6, 10))
STYLES = ("forecast-replies", "champions-lab", "ezpe")


class LeafWorker(Showdown):
    def __enter__(self):
        self.process = subprocess.Popen(["node", str(BRIDGE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        return self


class Collector:
    needs_proxy_evidence = True
    needs_own_proposals = True

    def __init__(self, worker, lineup, profiles, policy, root, focal, window, draws):
        self.worker, self.profiles, self.policy = worker, profiles, policy
        self.planner = PublicPlanner(profiles, worker, worlds=2, lineup_model=lineup, depth=3)
        self.case = None
        self.window = window
        self.counts = Counter()
        rng = Random(f"public-leaf-v1/{root}/{focal}")
        seeds = [[rng.randrange(65536) for _ in range(4)] for _ in range(draws + 1)]
        if len({tuple(seed) for seed in seeds}) != len(seeds):
            raise RuntimeError("Repeated branch or continuation draw")
        self.seed, *self.draws = seeds

    def __call__(self, decision):
        return self.policy(decision)

    def collect(self, decision, seat, evidence):
        foe = next(other for other in SEATS if other != seat)
        our_roster = self.planner.our_roster
        foe_roster = self.planner.joint.history.opponent_roster
        rosters = {seat: our_roster, foe: foe_roster}
        expected = {_key(action) for action in decision.actions}
        for team in self.planner._lineups(foe, evidence):
            lineups = {seat: self.planner.our_lineup, foe: team}
            prepared = self.worker.call("prepare", format=FORMAT, seat=seat, observation=decision.observation,
                                        rosters=[rosters[p] for p in SEATS], lineups=[lineups[p] for p in SEATS],
                                        events=evidence["events"], own_pp=evidence["own_pp"])
            if reason := prepared.get("reason"):
                self.counts["prepare_" + reason] += 1
                continue
            try:
                state = {view["seat"]: make_decision(decision.phase, view["raw"], view["templates"], view["seat"])
                         for view in prepared["views"] if view is not None}
            except ValueError:
                self.counts["unavailable_request"] += 1
                continue
            if state.keys() != set(SEATS) or {_key(a) for a in state[seat].actions} != expected:
                self.counts["reconstruction_mask"] += 1
                continue
            own = [action for action, _ in self.planner.joint.rank(decision)]
            tactical = tactical_actions(decision, card_profiles=self.profiles)
            actions = _diverse(_ordered(own[:2], tactical[:3], own, tactical), 6)
            replies, weights = _reply_distribution(state[foe], JointPolicy(self.profiles), self.profiles)
            if len(replies) < 2:
                continue
            matrix = self.worker.call("counterfactuals", seat=seat, ours=actions, replies=replies[:4],
                                      root_seed=self.seed, draws=self.draws)["matrix"]
            valid = sum(all(cell is not None for cell in row) for row in matrix)
            if valid >= 2:
                return {"move": actions, "weights": weights[:4], "matrix": matrix, "turn": decision.observation["turn"]}
            self.counts["insufficient_rows"] += 1
        return None

    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase == DRAFT:
            return self(decision)
        if decision.phase == PREVIEW:
            action = self(decision)
            self.planner.observe_preview(decision, action)
            return action
        self.planner.joint.observe(decision)
        turn = decision.observation["turn"]
        if self.case is None and self.window[0] <= turn <= self.window[1] and len(decision.actions) > 3 and not evidence["force_switch"]:
            self.counts["searched_roots"] += 1
            self.case = self.collect(decision, seat, evidence)
        action = self(decision)
        self.planner.joint.record(decision, action)
        return action


def shard(items, cards, args):
    profiles = load_card_profiles(cards, with_sets=True)
    lineup = ReplyLineup(MODELS / "lineup-belief.json", cards, profiles)
    translator, reconstruct = load_observer(args.quicksilver, args.ace_trainer)
    rows, counts = [], Counter()
    with ExitStack() as stack:
        show = stack.enter_context(Showdown())
        worker = stack.enter_context(LeafWorker(public_search=True))
        configure_worker(worker, cards, MODELS / "value-v2.json")
        arena = stack.enter_context(ArenaEngine(args.lab_runtime, args.quicksilver, bridge=champions_lab_opponent.BRIDGE))
        ezpe = stack.enter_context(ArenaEngine(args.ezpe_runtime, args.quicksilver, bridge=ezpe_opponent.RUNTIME))
        for i, root in items:
            held = i >= args.train_pools
            family = STYLES[i % 3] if held else STYLES[i % 2]
            for focal, foe in (SEATS, SEATS[::-1]):
                collector = Collector(worker, lineup, profiles, opponent(profiles, "joint" if i % 2 == 0 else "forecast"),
                                      root, focal, WINDOWS[(i // 3) % len(WINDOWS)], args.draws)
                if family == "champions-lab":
                    rival = champions_lab_opponent.ChampionsLabCourse(
                        arena, translator, reconstruct, cards, profiles, champions_lab_opponent.SEARCH)
                elif family == "ezpe":
                    rival = ezpe_opponent.EzpeCourse(ezpe, translator, reconstruct, cards, profiles)
                else:
                    rival = opponent(profiles, family)
                clocks = defaultdict(list)
                winner = play_game(show, cards, {focal: collector, foe: rival}, root, clocks)
                if any(event for times in clocks.values() for _, _, event in times):
                    raise RuntimeError(f"Clock or legality event collecting pool {root}")
                counts.update(collector.counts)
                counts["games"] += 1
                if collector.case is not None:
                    rows.append(collector.case | {"pool": root, "seat": focal, "family": family, "held": held, "rollin_winner": winner})
                    counts["positions"] += 1
    output = args.output / f"shard-{items[0][0]:04}.json.gz"
    with gzip_open(output, "xt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(rows, stream, separators=(",", ":"))
    return output.name, digest(output), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("quicksilver", "ace-trainer", "lab-source", "lab-runtime", "ezpe-source", "ezpe-runtime", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag, default in (("train-pools", 256), ("held-pools", 96), ("workers", 8), ("draws", 4)):
        parser.add_argument(f"--{flag}", type=int, default=default)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or min(args.train_pools, args.held_pools, args.workers, args.draws) < 1:
        parser.error("Use a new output and positive counts")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.train_pools + args.held_pools))
    pools = pools_for(cards, roots)
    old = (Path("."), *args.prior_workspace)
    if len(set(pools.values())) != len(roots) or any(not used_pools(cards, path).isdisjoint(pools.values()) for path in old):
        raise ValueError("Leaf labels must use different development pools")
    files = [Path(__file__), BRIDGE, MODELS / "value-v2.json", MODELS / "lineup-belief.json", Path("package-lock.json")]
    files.extend(Path("pokemon_agent") / name for name in ("search.cjs", "showdown.cjs", "planning_rollout.cjs",
                 "planning_interaction.cjs", "position85.cjs", "planning_value.cjs", "public_planning.py",
                 "planning_bench.py", "sim.py", "joint.py"))

    def snapshot():
        external = argparse.Namespace(opponent=external_matches.EZPE, source=args.ezpe_source,
                                      runtime=args.ezpe_runtime, quicksilver=args.quicksilver)
        return {"labels": {shard.as_posix(): digest(shard) for shard in files},
                "champions_lab": champions_lab_opponent.source_lock(args.lab_source, args.lab_runtime, args.quicksilver,
                                                                  args.ace_trainer, champions_lab_opponent.SEARCH),
                "ezpe": external_matches.source_lock(external)}

    locked = snapshot()
    save(args.output / "registration.json", {"pools": pools, "inputs": locked, "train_pools": args.train_pools,
         "held_pools": args.held_pools, "draws": args.draws, "windows": WINDOWS, "stage": "development",
         "branch_information": "public reconstruction with sampled opponent bring and new RNG, no actual future state",
         "terminal_labels": "Independent continuation draws with two native Showdown rollout policies",
         "cost_usd": 0.})
    started = perf_counter()
    hashes, totals = {}, Counter()
    for name, checksum, counts in parallel(shard, list(enumerate(roots)), args.workers, cards, args):
        hashes[name] = checksum
        totals.update(counts)
        print(f"{totals['games']}/{2 * len(roots)} games, {totals['positions']} public roots", flush=True)
    if totals["games"] != 2*len(roots) or locked != snapshot():
        raise RuntimeError("Incomplete matches or changed labeling inputs")
    save(args.output / "completed.json", {"counts": dict(totals), "shards": hashes, "seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
