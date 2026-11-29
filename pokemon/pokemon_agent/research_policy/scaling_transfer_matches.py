"""Measure whether added terminal supervision transfers to complete games."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from time import perf_counter

from ..battle_league import configure_torch, load_model
from ..battle_value import opponent
from ..blind85 import used_pools
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, DRAFT, PREVIEW
from ..joint import JointPolicy
from ..research_learn80.qualify import summarize
from ..sim import SEATS, Showdown, play_game
from ..tactics import load_card_profiles
from .abra_opponent import ABRA, AbraCourse, AbraEngine, fingerprints
from .scout_matches import SearchScout
from .terminal_gate_audit import digest, model_identity


RIVALS = ("forecast-replies", ABRA)
ARMS = ("Joint", "30M-parent", "30M-terminal", "50M-parent", "50M-terminal")


class ActionValuePolicy(JointPolicy):
    def __init__(self, profiles, model):
        super().__init__(profiles)
        self.scout = SearchScout(profiles, model)
        self.scored = self.changed = 0

    def __call__(self, decision):
        if decision.phase != BATTLE or len(decision.actions) < 2:
            return super().__call__(decision)
        self.observe(decision)
        _, scores, menu = self.scout.infer(decision, self.history)
        chosen = decision.validate(menu[int(scores.argmax())])
        self.scored += 1
        self.changed += chosen != self.rank(decision)[0][0]
        self.scout.remember(chosen)
        self.record(decision, chosen)
        return chosen


def evaluate(roots, cards, settings):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    models = [load_model(path, cards) for path in settings.checkpoint]
    rows = {}
    with Showdown() as simulator, AbraEngine(settings.abra_source) as worker:
        for root in roots:
            rows[root] = block = {}
            for rival in RIVALS:
                block[rival] = arms = []
                for model in (None, *models):
                    pair = []
                    for actor, other in (SEATS, SEATS[::-1]):
                        learner = ActionValuePolicy(profiles, model) if model else JointPolicy(profiles)
                        foe = (AbraCourse(worker, settings.parser_source, settings.parser_runtime, cards, profiles)
                               if rival == ABRA else opponent(profiles, rival))
                        samples = defaultdict(list)
                        winner = play_game(simulator, cards, {actor: learner, other: foe}, root, samples)
                        for timings in samples.values():
                            phases = [phase for phase, _, _ in timings]
                            if (phases.count(DRAFT) != 6 or phases.count(PREVIEW) != 1 or BATTLE not in phases or
                                    any(event for _, _, event in timings)):
                                raise RuntimeError(f"Incomplete or invalid scaling match at {root}")
                        pair.append({"won": winner == actor, "drew": winner is None, "actor": actor,
                                     "moving_ms": [ms for phase, ms, _ in samples[actor] if phase == BATTLE],
                                     "chose_diff": getattr(learner, "changed", 0),
                                     "n_scored": getattr(learner, "scored", 0)})
                    arms.append(pair)
    return rows


def lock(args):
    return {"matches_source": digest(Path(__file__)),
            "checkpoints": dict(zip(ARMS[1:], map(model_identity, args.checkpoint), strict=True)),
            "abra": fingerprints(args.abra_source, args.parser_source, args.parser_runtime),
            "rivals": RIVALS, "stage": "development", "api": 0}


def run(args):
    if args.output.exists() or args.pairs < 4 or not 1 <= args.workers <= args.pairs:
        raise ValueError("Use fresh output, at least four pools and one or more workers")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(pools) or any(
            not used_pools(cards, place).isdisjoint(pools.values()) for place in (Path("."), *args.prior_workspace)):
        raise ValueError("Transfer qualification requires entirely unused pools")
    inputs = lock(args)
    save(args.output / "registration.json", {"pools": pools, **inputs})
    started = perf_counter()
    results = {}
    slices = [roots[index::args.workers] for index in range(args.workers)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as worker:
        for rows in worker.map(evaluate, slices, [cards] * args.workers, [args] * args.workers):
            results.update(rows)
            print(f"Measured {len(results)} of {len(roots)} scaling transfer pools", flush=True)
    if inputs != lock(args) or {str(root) for root in results} != set(pools):
        raise RuntimeError("Scaling transfer inputs changed or pools are missing")
    report = {arm: {rival: summarize(list(results.values()), index, rival) for rival in RIVALS}
              for index, arm in enumerate(ARMS)}
    for capacity in ("30M", "50M"):
        parent, terminal = [ARMS.index(f"{capacity}-{stage}") for stage in ("parent", "terminal")]
        for rival in RIVALS:
            gains = [mean(g["won"] for g in row[rival][terminal]) - mean(g["won"] for g in row[rival][parent])
                     for row in results.values()]
            report[ARMS[terminal]][rival]["vs_parent"] = {"delta": mean(gains), "ci95": mean_ci(gains)}
    save(args.output / "matches.json", {"pools": pools, "records": results, "report": report,
                                      "wall_seconds": perf_counter() - started, "stage": "development"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("abra-source", "parser-source", "parser-runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, nargs=4, required=True,
                        metavar=("30M_PARENT", "30M_TERMINAL", "50M_PARENT", "50M_TERMINAL"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    run(parser.parse_args())
