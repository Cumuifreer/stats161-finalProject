"""Separate the value of league fine-tuning in Preview and Battle."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from ..blind85 import used_pools
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import PREVIEW, ident
from ..sim import SEATS, Showdown, play_game
from ..tactics import load_card_profiles
from . import pikapro_entities, pikapro_matches


ARMS = {"control": (0, 0), "preview": (1, 0), "battle": (0, 1), "both": (1, 1)}


class SplitPolicy(pikapro_matches.LearnedCourse):
    def __init__(self, rl, preview, battle, allowed, cards, profiles, mode, typing):
        super().__init__(rl, battle, allowed, cards, profiles, "cpu", mode, typing)
        self.preview_model, self.battle_model = preview, battle
        self.lineup = None

    def choose_with_public_history(self, decision, seat, evidence):
        self.model = self.preview_model if decision.phase == PREVIEW else self.battle_model
        action = super().choose_with_public_history(decision, seat, evidence)
        if decision.phase == PREVIEW:
            self.lineup = action
        return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "runtime", "anchor", "trained", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--opponent", choices=("joint", "forecast-replies"), required=True)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or args.pairs < 2:
        parser.error("Use fresh output and at least two paired pools")
    args.device = "cpu"
    cards = read(CATALOG)
    roots = range(args.seed, args.seed + args.pairs)
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != args.pairs or any(not used_pools(cards, path).isdisjoint(pools.values())
                                                   for path in (Path("."), *args.prior_workspace)):
        raise ValueError("The phase ablation requires fresh development pools")
    files = (Path(__file__), Path(pikapro_matches.__file__), Path(pikapro_entities.__file__),
             Path("pokemon_agent/showdown.cjs"), Path("package-lock.json"),
             args.anchor, args.trained, *(path.parent / "config.json" for path in (args.anchor, args.trained)))

    def lock():
        return {str(file): sha256(file.read_bytes()).hexdigest() for file in files}

    locked = lock()
    torch.set_num_threads(1)
    rl, [(anchor, allowed, mode, typing), (trained, trained_mask, trained_mode, trained_typing)] = pikapro_matches.load(
        args, [args.anchor, args.trained], cards)
    if not np.array_equal(allowed, trained_mask) or (mode, typing) != (trained_mode, trained_typing):
        raise ValueError("Phase control requires the same legal projection and observation")
    save(args.output / "registration.json", {"pools": pools, "sources": locked, "opponent": args.opponent,
         "arms": ARMS, "api_attempts": 0})
    profiles = load_card_profiles(cards, with_sets=True)
    indexed = {ident(card["species"]): card for card in cards}
    models = (anchor, trained)
    reports, wins, clocks = defaultdict(list), defaultdict(list), Counter()
    start = perf_counter()
    with Showdown() as engine:
        for root in roots:
            batch = {}
            for arm, (preview, battle) in ARMS.items():
                games = []
                for seat in SEATS:
                    policy = SplitPolicy(rl, models[preview], models[battle], allowed, indexed, profiles, mode, typing)
                    other = pikapro_matches.teacher_policy(profiles, args.opponent)
                    policies = {s: policy if s == seat else other for s in SEATS}
                    samples = defaultdict(list)
                    winner = play_game(engine, cards, policies, root, samples)
                    games.append({"seat": seat, "winner": winner, "clocks": dict(samples), "model": dict(policy.metrics)})
                    clocks.update(event for rows in samples.values() for _, _, event in rows if event)
                batch[arm] = games
                reports[arm].extend(dict(game["model"]) for game in games)
                wins[arm].append(mean(game["winner"] == game["seat"] for game in games))
            save(args.output / "batches" / f"{root}.json", batch)
    if lock() != locked:
        raise RuntimeError("Inputs changed during the phase ablation")
    effects = {arm: [x - y for x, y in zip(row, wins["control"], strict=True)] for arm, row in wins.items()}
    interaction = [a - b - c + d for a, b, c, d in zip(wins["both"], wins["battle"], wins["preview"],
                                                        wins["control"], strict=True)]
    report = {arm: {"wins": round(sum(matches) * 2), "games": args.pairs * 2, "ci95": mean_ci(matches),
                    "gain": mean(effects[arm]), "gain_ci95": mean_ci(effects[arm]),
                    "model": dict(sum((Counter(metrics) for metrics in reports[arm]), Counter()))}
              for arm, matches in wins.items()}
    save(args.output / "report.json", {"report": report, "pools": pools, "clock_events": dict(clocks),
         "wall_seconds": perf_counter() - start, "opponent": args.opponent,
         "interaction": {"difference": mean(interaction), "ci95": mean_ci(interaction)}})
    print(report, flush=True)


if __name__ == "__main__":
    main()
