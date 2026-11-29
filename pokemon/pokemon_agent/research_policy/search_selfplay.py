"""Generate fresh paired full matches with public-information search teachers."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import numpy as np

from ..battle_league import LearnedPolicy, configure_torch, load_model
from ..battle_value import opponent
from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, DRAFT, PREVIEW
from ..joint import JointPolicy
from ..planning_bench import configure_worker
from ..public_planning import PublicPlanner
from ..reply_lineup import ReplyLineup
from ..research_learn80.distill_search import SearchExamples
from ..research_learn80.qualify import Learner
from ..search import _key
from ..sim import DRAFT_SIZE, SEATS, Showdown, fingerprint, play_game
from ..tactics import load_card_profiles


FIELDS = ("state", "actions", "cards", "mons", "legal", "teacher", "behavior",
          "outcome", "branches", "root", "turn", "forced", "search", "scored")
MODELS = Path("checkpoints/public-planning-v1")


class Teacher(PublicPlanner):
    def __init__(self, profiles, worker, budget, lineup, examples, seed, style):
        super().__init__(profiles, worker, worlds=2 if style else 1, samples=1, candidate_limit=11,
                         min_edge=.07, depth=3, interaction=True, lineup_model=lineup, move_budget=budget)
        self.examples = examples
        self.rng = Random(seed)
        self.style = style
        self.rows = []

    def _score(self, world, seat, actions, seeds, deadline, depth):
        values = super()._score(world, seat, actions, seeds, deadline, depth)
        if values is not None:
            for action, score in zip(actions, values, strict=True):
                self.evaluated[depth][_key(action)].append(score - values[0])
        return values

    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase != BATTLE:
            ranked = self.joint.rank(decision)
            spread = 1 + self.style if decision.phase == PREVIEW else 1 + self.style + self.rng.randrange(2)
            chosen = ranked[self.rng.randrange(min(len(ranked), spread))][0]
            if decision.phase == PREVIEW:
                self.observe_preview(decision, chosen)
            return chosen
        self.evaluated = {depth: defaultdict(list) for depth in (1, 2)}
        features, menu = self.examples.encode_menu(decision, self.joint) if len(decision.actions) > 1 else (None, [])
        chosen = self(decision, seat, evidence)
        if chosen not in menu:
            self.counts["outside_training_menu"] += len(decision.actions) > 1
            return chosen
        positions = len(features[4])
        values = [0.] * positions
        mask = [False] * positions
        for index, action in enumerate(menu):
            key = _key(action)
            one, two = self.evaluated[1].get(key), self.evaluated[2].get(key)
            if one is not None or two is not None:
                values[index] = (.42 * fmean(one) + .58 * fmean(two) if one and two else fmean(two or one))
                mask[index] = True
        if sum(mask) >= 2:
            self.counts["soft_label_positions"] += 1
            self.counts["scored_action_labels"] += sum(mask)
        self.rows.append((*features, menu.index(chosen), decision.observation["turn"],
                          not all(decision.observation["active"]), values, mask))
        return chosen


def collect(roots, cards, output, archived, budget):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    examples = SearchExamples(profiles)
    lineup = ReplyLineup(MODELS / "lineup-belief.json", cards, profiles)
    previous = load_model(archived, cards) if archived else None
    counts, rows = Counter(), []
    started = perf_counter()
    with Showdown() as engine, Showdown(public_search=True) as worker:
        configure_worker(worker, cards, MODELS / "value-v2.json")
        for root in roots:
            pool = Random(root).sample(cards, DRAFT_SIZE)
            for leg, seat in enumerate(SEATS):
                foe = SEATS[1 - leg]
                policies = {seat: Teacher(profiles, worker, budget, lineup, examples, root * 4 + leg, leg)}
                style = ("search", "search", "forecast-replies", "forecast", "learned")[root % 5]
                if style == "search":
                    policies[foe] = Teacher(profiles, worker, budget, lineup, examples, root * 4 + leg + 2, 1 - leg)
                elif style == "learned":
                    policies[foe] = Learner(profiles, examples, previous, value_only=True) if previous else JointPolicy(profiles)
                else:
                    policies[foe] = opponent(profiles, style)
                clocks = defaultdict(list)
                winner = play_game(engine, cards, policies, 2 * root + leg, clocks, pool=pool)
                if any(event for series in clocks.values() for _, _, event in series):
                    raise RuntimeError(f"Illegal action or clock event in training pool {root}")
                if any(sum(phase == DRAFT for phase, _, _ in clocks[player]) != 6 or
                       sum(phase == PREVIEW for phase, _, _ in clocks[player]) != 1 for player in SEATS):
                    raise RuntimeError("Public-search self-play requires both setup phases")
                counts["games"] += 1
                counts["public_search_selfplay"] += style == "search"
                counts[f"rival:{style}"] += 1
                for position, player in enumerate(SEATS):
                    policy = policies[player]
                    if not isinstance(policy, Teacher):
                        continue
                    counts.update(policy.counts)
                    label = .5 if winner is None else float(winner == player)
                    episode = 4 * root + 2 * leg + position
                    rows.extend((*features, action, action, label, [-1.] * len(features[4]),
                                 episode, turn, forced, values, mask)
                                for *features, action, turn, forced, values, mask in policy.rows)
    floats = {"state", "actions", "mons", "outcome", "branches", "search"}
    bools = {"legal", "forced", "scored"}
    table = {key: np.asarray(column, dtype=np.float32 if key in floats else np.bool_ if key in bools else np.int32)
             for key, column in zip(FIELDS, zip(*rows, strict=True), strict=True)}
    np.savez_compressed(output, **table)
    return dict(counts, rows=len(rows), worker_seconds=perf_counter()-started)


def reserved_pools(cards, workspaces, manifests):
    found = used_pools(cards)
    for workspace in workspaces:
        found.update(used_pools(cards, workspace))
    for path in manifests:
        found.update(read(path)["pools"].values())
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pools", type=int, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shard-size", type=int, default=16)
    parser.add_argument("--budget", type=float, default=.32)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--archived", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.workers, args.shard_size, args.pools) < 1 or not .13 <= args.budget <= 1.:
        parser.error("Use a fresh output, positive counts and bounded teacher time")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pools))
    pools = pools_for(cards, roots)
    unique = set(pools.values())
    if len(unique) != args.pools or not reserved_pools(cards, args.prior_workspace, args.exclude).isdisjoint(unique):
        raise ValueError("Training requires distinct unused card pools")
    save(args.output / "pools.json", dict(pools=pools, catalog=fingerprint(cards), budget=args.budget,
                                         source_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))
    started = perf_counter()
    totals = Counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        jobs = [executor.submit(collect, roots[i:i+args.shard_size], cards,
                                args.output / f"{roots[i]}.npz", args.archived, args.budget)
                for i in range(0, len(roots), args.shard_size)]
        for job in as_completed(jobs):
            totals.update(job.result())
            print(dict(totals), flush=True)
    save(args.output / "completed.json", dict(counts=dict(totals), seconds=perf_counter()-started))


if __name__ == "__main__":
    main()
