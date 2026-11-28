"""Compare supervised and league-trained nominations with matched full-match openings."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from .. import lab85, quicksilver80
from ..blind85 import used_pools
from ..draft_league import pools_for, read, save
from ..game import PREVIEW, ident
from ..pivot import PivotOpponent
from ..planning_bench import paired_gain
from ..research_ai85 import study
from ..sim import SEATS
from ..strength import summarize
from ..strength85 import FROZEN_PACKAGE
from . import pikapro_matches, pikapro_search_study, pikapro_selfplay, reply_guard_fixed_setup
from .pikapro_parity import WHEEL
from .terminal_gate_audit import digest


ARMS = ("frozen", "supervised-proposal", "league-proposal")
RIVALS = ("baseline70", lab85.QUICKSILVER, "pivot-pressure")
OpeningReplay = reply_guard_fixed_setup.OpeningReplay


@lru_cache(maxsize=1)
def models(source, runtime, parent, trained):
    torch.set_num_threads(1)
    rl, actors = pikapro_matches.load(SimpleNamespace(source=source, runtime=runtime, device="cpu"),
                                      (parent, trained), read(lab85.CATALOG))
    for _, _, mode, typing in actors:
        if (mode, typing) != ("legacy", "masked"):
            raise ValueError("Use the two masked-action checkpoints for this comparison")
    if not np.array_equal(actors[0][1], actors[1][1]):
        raise ValueError("The models must use the same legal action indexing")
    return rl, actors


def evaluate(root, cards, rival, args, spec):
    original = lab85.play
    settings = (args.source, args.runtime, args.anchor, args.trained)
    rl, actors = models(*settings)
    indexed = {ident(card["species"]): card for card in cards}
    setups = {}

    def capture(experiment, catalog, root, seat, rival, foe, index, candidate):
        game = original(experiment, catalog, root, seat, rival, foe, index, candidate)
        preview = candidate.preview
        setups[seat] = deepcopy((game["roster"], game["lineups"], preview.opposition_forecast,
                                  getattr(preview.lead_prior, "agreement", None)))
        return game

    def play(experiment, catalog, root, seat, rival, foe, index, candidate):
        roster, lineup, forecast, agreement = setups[seat]
        other = next(s for s in SEATS if s != seat)
        own = OpeningReplay(candidate, roster[seat], lineup[seat], forecast, agreement)
        opponent = OpeningReplay(foe, roster[other], lineup[other])
        model, allowed, mode, typing = actor
        proposal = pikapro_matches.LearnedCourse(rl, model, allowed, indexed, candidate.battle.profiles,
                                                "cpu", mode, typing)

        def choose(decision, seat, evidence):
            if decision.phase == PREVIEW:
                proposal.local.observe(decision)
                proposal.channel.receive(decision, seat, evidence)
                return own(decision)
            return candidate.choose_with_public_history(decision, seat, evidence)

        with ExitStack() as stack:
            pikapro_search_study.install(stack, candidate, proposal)
            stack.enter_context(patch.object(own, "choose_with_public_history", choose))
            if isinstance(foe, PivotOpponent):
                native_setup = foe.choose_setup

                def replay(decision):
                    native_setup(decision)
                    return opponent(decision)

                stack.enter_context(patch.object(foe, "choose_setup", replay))
            else:
                foe = opponent
            game = original(experiment, catalog, root, seat, rival, foe, index, own)
        if (game["roster"], game["lineups"]) != (roster, lineup):
            raise RuntimeError("The prescribed opening changed")
        game["typed_proposer"] = dict(proposal.metrics)
        return game

    with patch.object(lab85, "play", capture):
        frozen, cpu = study.evaluate_arm(root, cards, rival, args, "frozen", spec)
    output = {ARMS[0]: frozen}
    for arm, actor in zip(ARMS[1:], actors, strict=True):
        with patch.object(lab85, "play", play):
            games, seconds = study.evaluate_arm(root, cards, rival, args, "frozen", spec)
        if any((a["battle_seed"], a["actor"], a["first"]) != (b["battle_seed"], b["actor"], b["first"])
               for a, b in zip(frozen, games, strict=True)):
            raise RuntimeError("A replay changed seat, order or the battle seed")
        output[arm] = games
        cpu += seconds
    return output, cpu


def snapshot(args, cards, spec):
    wheel = args.source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl"
    if digest(wheel) != WHEEL:
        raise ValueError("Unexpected Pikapro wheel")
    source = (pikapro_matches, pikapro_selfplay, pikapro_search_study, reply_guard_fixed_setup)
    files = [Path(__file__), wheel, *(Path(module.__file__) for module in source), args.anchor, args.trained]
    files.extend(path.parent / "config.json" for path in (args.anchor, args.trained))
    return study.snapshot(args, cards, spec) | {
        "proposal_files": {str(path): digest(path) for path in files},
        "opening": "execute original full match then replay fixed Draft, Preview and Battle seed",
        "proposal": "both checkpoints replace the same last legal search proposal under the original cap",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ace-trainer", "quicksilver", "anchor", "trained", "runtime", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--opponents", choices=RIVALS, nargs="+", required=True)
    parser.add_argument("--teacher", type=Path, default=Path("checkpoints/research-learn80/preview-outcome-v1"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--pairs", required=True, type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or min(args.pairs, args.workers) < 1 or len(set(args.opponents)) != len(args.opponents):
        parser.error("Use a fresh output directory, distinct opponents and positive counts")
    if "baseline70" in args.opponents and not (FROZEN_PACKAGE / "showdown.cjs").is_file():
        parser.error("Set POKEMON_FROZEN_BASELINE_PACKAGE to the archived 70 percent pokemon_agent directory")
    args.arms, args.lineup, args.deepseek = ARMS, args.teacher, None
    cards = read(lab85.CATALOG)
    spec = read(Path("checkpoints/research80/draft-bundles-candidate.json"))
    roots = range(args.seed, args.seed + args.pairs)
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(pools) or any(not used_pools(cards, root).isdisjoint(pools.values())
                                                   for root in (Path("."), *args.prior_workspace)):
        raise ValueError("The comparison needs fresh development pools")
    inputs = snapshot(args, cards, spec)
    models(args.source, args.runtime, args.anchor, args.trained)
    save(args.output / "registration.json", {"pools": pools, "frozen": inputs, "max_api_attempts": 0})
    all_games = {arm: {str(root): {} for root in roots} for arm in ARMS}
    start = perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as executor:
        jobs = {executor.submit(evaluate, root, cards, rival, args, spec): (str(root), rival)
                for root in roots for rival in args.opponents}
        for future in as_completed(jobs):
            root, rival = jobs[future]
            try:
                result, cpu = future.result()
            except Exception:
                for other in jobs:
                    other.cancel()
                raise
            for arm, games in result.items():
                if {game["actor"] for game in games} != set(SEATS):
                    raise RuntimeError("Missing paired seats")
                all_games[arm][root][rival] = games
            save(args.output / "batches" / f"{root}-{rival}.json", result | {"python_cpu": cpu})
            print(f"Completed {root} {rival} with identical setup", flush=True)
    if snapshot(args, cards, spec) != inputs:
        raise RuntimeError("Registered inputs changed")
    results = {arm: {rival: summarize([case[rival] for case in data.values()])
                     for rival in args.opponents} for arm, data in all_games.items()}
    for arm in ARMS[1:]:
        for rival in args.opponents:
            results[arm][rival]["gain_vs_frozen"] = paired_gain(all_games[arm], all_games["frozen"], rival)
    for rival in args.opponents:
        results["league-proposal"][rival]["gain_vs_supervised"] = paired_gain(
            all_games["league-proposal"], all_games["supervised-proposal"], rival)
    for report in results.values():
        quicksilver80.print_report(report)
    save(args.output / "matches.json", {"pools": pools, "records": all_games, "report": results,
         "stage": "conditional Battle ablation", "wall_seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
