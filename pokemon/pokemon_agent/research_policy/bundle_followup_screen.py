"""Screen consecutive-pick completion in whole Showdown games with matched continuations."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from ..battle_value import opponent
from ..blind85 import input_files, used_pools
from ..draft_bundles import DraftBundles
from ..draft_coverage import Coverage
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..game import DRAFT
from ..sim import SEATS, Showdown, play_game
from . import champions_lab_opponent, complete_bundles
from .champteams_opponent import ArenaEngine, load_observer
from .terminal_gate_audit import digest


ARMS = {"frozen-draft": DraftBundles, "confirmed-followup": complete_bundles.CompleteBundles}
OPPONENTS = ("legacy-draft-forecast", "champions-lab")


class DraftWithContinuation:
    def __init__(self, draft, continuation):
        self.draft, self.continuation = draft, continuation
        self.picks = []

    def __call__(self, decision):
        if decision.phase != DRAFT:
            return self.continuation(decision)
        choice = self.draft(decision)
        self.picks.append(choice["card_id"])
        return choice


def measure(roots, cards, args):
    torch.set_num_threads(1)
    records = {}
    with ExitStack() as stack:
        experiment = Coverage(stack, cards)
        simulator = stack.enter_context(Showdown())
        engine = stack.enter_context(ArenaEngine(args.runtime, args.quicksilver, bridge=champions_lab_opponent.BRIDGE))
        translator, rebuild = load_observer(args.quicksilver, args.ace_trainer)
        for root in roots:
            cells = records.setdefault(root, {})
            for name in OPPONENTS:
                for seat, foe in (SEATS, SEATS[::-1]):
                    for arm, constructor in ARMS.items():
                        draft = constructor(experiment, review_picks=(2, 4, 6, 8))
                        focal = DraftWithContinuation(draft, opponent(experiment.profiles, "forecast-replies"))
                        if name == "legacy-draft-forecast":
                            rival = DraftWithContinuation(lambda d: experiment.choose(d, "champion"),
                                                          opponent(experiment.profiles, "forecast"))
                        else:
                            rival = champions_lab_opponent.ChampionsLabCourse(
                                engine, translator, rebuild, cards, experiment.profiles, champions_lab_opponent.SEARCH)
                        clocks = defaultdict(list)
                        winner = play_game(simulator, cards, {seat: focal, foe: rival}, root, clocks)
                        if any(event for series in clocks.values() for _, _, event in series):
                            raise RuntimeError(f"Clock or action error at pool {root}")
                        cells.setdefault(name, {}).setdefault(arm, []).append({
                            "winner": winner, "actor": seat, "picks": focal.picks, "counts": dict(draft.counts),
                            "draft_ms": [ms for phase, ms, _ in clocks[seat] if phase == DRAFT],
                        })
    return records


def summarize(records, opponent_name):
    count = Counter()
    latency = defaultdict(list)
    differences = []
    changed = 0
    for group in records.values():
        a, b = (group[opponent_name][arm] for arm in ARMS)
        values = []
        for left, right in zip(a, b, strict=True):
            if left["actor"] != right["actor"]:
                raise ValueError("The paired seats differ")
            values.append((right["winner"] == right["actor"]) - (left["winner"] == left["actor"]))
            changed += left["picks"] != right["picks"]
        differences.append(mean(values))
        for arm, rows in zip(ARMS, (a, b), strict=True):
            count[arm] += sum(g["winner"] == g["actor"] for g in rows)
            latency[arm].extend(ms for g in rows for ms in g["draft_ms"])
        count.update({key: sum(row["counts"].get(key, 0) for row in b)
                      for key in {k for row in b for k in row["counts"] if k.startswith("followup_")}})
    return {"counts": dict(count), "games_per_arm": 2*len(records), "changed_drafts": changed,
            "paired_gain": mean(differences), "paired_95": mean_ci(differences),
            "draft_p95_ms": {arm: sorted(values)[min(len(values)-1, int(.95*len(values)))]
                             for arm, values in latency.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("quicksilver", "ace-trainer", "source", "runtime", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--pairs", required=True, type=int)
    parser.add_argument("--workers", default=5, type=int)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or args.pairs < 2 or args.workers < 1:
        parser.error("Use a new output path, multiple pools, and positive workers")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    if len(pools) != len(set(pools.values())) or any(not used_pools(cards, path).isdisjoint(pools.values())
                                                   for path in (Path("."), *args.prior_workspace)):
        raise ValueError("The draft screen requires fresh development pools")

    def snapshot():
        files = input_files(args.ace_trainer, None, None, None, None)
        files.update({str(p): digest(p) for p in (Path(__file__), Path(complete_bundles.__file__))})
        external = champions_lab_opponent.source_lock(args.source, args.runtime, args.quicksilver,
                                                     args.ace_trainer, champions_lab_opponent.SEARCH)
        return dict(files=files, external=external)

    locked = snapshot()
    save(args.output / "registration.json", {"pools": pools, "source": locked, "arms": list(ARMS),
         "opponents": OPPONENTS, "evaluation": "forecast-replies continuation for both candidate arms",
         "stage": "development full matches", "api_cost_usd": 0})
    start = perf_counter()
    records = {}
    for batch in parallel(measure, roots, args.workers, cards, args):
        if records.keys() & batch.keys():
            raise RuntimeError("Repeated card pool")
        records.update(batch)
        print(f"{len(records)}/{len(roots)} paired pools", flush=True)
    if locked != snapshot() or records.keys() != set(roots):
        raise RuntimeError("Research inputs changed or matches went missing")
    report = {rival: summarize(records, rival) for rival in OPPONENTS}
    save(args.output / "matches.json", {"pools": pools, "records": records, "report": report,
                                       "wall_seconds": perf_counter() - start})
    print(report, flush=True)


if __name__ == "__main__":
    main()
