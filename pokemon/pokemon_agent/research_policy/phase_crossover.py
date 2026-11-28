"""Cross the two frozen Preview and Battle policies on identical legal drafts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from .. import lab85, quicksilver80
from ..blind85 import used_pools
from ..combination_preview import signature
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import DRAFT
from ..research80.forecast import EnsembleLeadPrior
from ..sim import SEATS
from ..strength import summarize
from .reply_guard_fixed_setup import OpeningReplay
from .setup_ablation import BASE_EVALUATE, BASE_SNAPSHOT


RIVAL = "baseline70"
ARMS = ("native", "both-swapped", "preview-swapped", "battle-swapped")
# Orient each outcome to the seat originally occupied by the current champion.
CONTRASTS = {
    "preview": {"native": .5, "preview-swapped": -.5, "battle-swapped": .5, "both-swapped": -.5},
    "battle": {"native": .5, "battle-swapped": -.5, "preview-swapped": .5, "both-swapped": -.5},
    "interaction": {"native": 1, "battle-swapped": -1, "preview-swapped": -1, "both-swapped": 1},
}


class DraftReplay(OpeningReplay):
    """Play recorded legal picks, letting the assigned Preview see the public draft."""

    def __init__(self, policy, picks):
        super().__init__(policy, picks, None)

    def __call__(self, decision):
        if decision.phase == DRAFT:
            prior = getattr(self.policy.preview, "lead_prior", None)
            if isinstance(prior, EnsembleLeadPrior):
                prior.observe(decision)
            return super().__call__(decision)
        return self.policy(decision)


def evaluate(root, cards, args, spec):
    original_play = lab85.play
    deployments = {arm: {} for arm in ARMS[:2]}
    handoffs = {}
    games = {}

    def play(experiment, catalog, seed, seat, rival, peer, indexed, current):
        other = next(name for name in SEATS if name != seat)
        current_seat = other if arm in ("both-swapped", "battle-swapped") else seat
        players = {current_seat: current, next(name for name in SEATS if name != current_seat): peer}
        if arm == "native":
            result = original_play(experiment, catalog, seed, seat, rival, peer, indexed, current)
        else:
            rosters = deployments["native"][seat]["roster"]
            if arm == "both-swapped":
                players = {name: DraftReplay(policy, rosters[name]) for name, policy in players.items()}
            else:
                lineup_arm = "both-swapped" if arm == "preview-swapped" else "native"
                lineups = deployments[lineup_arm][seat]["lineups"]
                forecast, agreement = handoffs[seat, current_seat]
                players = {
                    name: OpeningReplay(policy, rosters[name], lineups[name],
                                        forecast if name == current_seat else None,
                                        agreement if name == current_seat else None)
                    for name, policy in players.items()
                }
            result = original_play(experiment, catalog, seed, seat, rival, players[other], indexed, players[seat])
            reference = deployments["native"][seat]
            if any(result[key] != reference[key] for key in ("roster", "actor", "first", "battle_seed")):
                raise RuntimeError("The replay changed the legal draft, seating, or Battle seed")
            if arm != "both-swapped" and result["lineups"] != lineups:
                raise RuntimeError("The replay changed a submitted Preview choice")
        if arm in deployments:
            deployments[arm][seat] = result
            handoffs[seat, current_seat] = deepcopy(
                (current.preview.opposition_forecast, current.preview.lead_prior.agreement))
        result["current_battle_seat"] = current_seat
        result["current_preview_seat"] = other if arm in ("both-swapped", "preview-swapped") else seat
        return result

    cpu = 0.
    for arm in ARMS:
        with patch.object(lab85, "play", play):
            games[arm], elapsed = BASE_EVALUATE(root, cards, RIVAL, args, "frozen", spec)
        if {game["actor"] for game in games[arm]} != set(SEATS):
            raise RuntimeError("Each cell must include both seat assignments")
        cpu += elapsed
    return {"games": games, "python_cpu_seconds": cpu}


def report(batches):
    cells = {name: summarize([batch["games"][name] for batch in batches]) for name in ARMS}
    contrasts = {}
    for name, weights in CONTRASTS.items():
        differences = [sum(weights[arm] * mean(g["actor"] == g["winner"] for g in pair)
                           for arm, pair in batch["games"].items()) for batch in batches]
        contrasts[name] = {"difference": mean(differences), "paired_95": mean_ci(differences)}
    changes = {"bring": 0, "leads": 0, "either": 0, "decisions": 0}
    for batch in batches:
        native = {game["actor"]: game["lineups"] for game in batch["games"]["native"]}
        for game in batch["games"]["both-swapped"]:
            for seat in SEATS:
                before = signature(native[game["actor"]][seat])
                after = signature(game["lineups"][seat])
                changes["bring"] += before[0] != after[0]
                changes["leads"] += before[1] != after[1]
                changes["either"] += before != after
                changes["decisions"] += 1
    return {"cells": cells, "paired_effects": contrasts, "preview_changes": changes,
            "api_attempts": 0, "python_cpu_seconds": sum(batch["python_cpu_seconds"] for batch in batches)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ace-trainer", "quicksilver", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--teacher", type=Path, default=Path("checkpoints/research-learn80/preview-outcome-v1"))
    args = parser.parse_args()
    if args.output.exists() or min(args.pairs, args.workers) < 1:
        parser.error("Provide positive counts and an unused output directory")
    args.opponents, args.arms, args.lineup, args.deepseek = [RIVAL], list(ARMS), args.teacher, None
    cards = read(CATALOG)
    spec = read(Path("checkpoints/research80/draft-bundles-candidate.json"))
    roots = range(args.seed, args.seed + args.pairs)
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != args.pairs or any(
            not used_pools(cards, workspace).isdisjoint(pools.values())
            for workspace in (Path("."), *args.prior_workspace)):
        raise ValueError("The crossover requires fresh distinct development pools")

    def lock():
        return BASE_SNAPSHOT(args, cards, spec) | {"crossover_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                                                   "replay_sha256": sha256(Path(__file__).with_name(
                                                       "reply_guard_fixed_setup.py").read_bytes()).hexdigest()}

    locked = lock()
    save(args.output / "registration.json", {"stage": "conditional development, not an acceptance benchmark",
         "pools": pools, "locked": locked, "max_api_attempts": 0, "contrasts": CONTRASTS,
         "protocol": "native live Draft; crossed Preview/Battle assignments; identical Draft and RNG per seating"})
    batches = {}
    began = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        jobs = {executor.submit(evaluate, root, cards, args, spec): root for root in roots}
        for job in as_completed(jobs):
            root = jobs[job]
            batches[root] = job.result()
            save(args.output / "batches" / f"{root}.json", batches[root])
            print(f"Completed all eight cells/seats for pool {root}", flush=True)
    if lock() != locked:
        raise RuntimeError("The crossover inputs changed")
    results = report([batches[root] for root in roots])
    save(args.output / "report.json", results | {"pools": pools, "wall_seconds": perf_counter() - began})
    quicksilver80.print_report(results["cells"])
    for name, difference in results["paired_effects"].items():
        print(name, difference, flush=True)


if __name__ == "__main__":
    main()
