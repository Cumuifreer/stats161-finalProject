"""Train Preview value on strong draft rosters and diverse Battle continuations."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from ..battle_league import configure_torch
from ..blind85 import used_pools
from ..combination_preview import encode_action, encode_rows, encode_team, preview_snapshot
from ..combination_space import CardSpace
from ..draft_bundles import DraftBundles
from ..draft_coverage import Coverage
from ..draft_counterfactual import PREDICTOR
from ..draft_last_pick import sample_game
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..draft_matchups import ATTENTION, BASELINE, PAIRWISE
from ..research_learn80.preview_outcome import PreviewOutcome
from ..research_learn80.preview_population import SHAPE, candidates, fit
from ..sim import SEATS, Showdown, _draft, fingerprint
from ..tactics import tactical_actions
from .abra_opponent import AbraEngine, fingerprints
from .preview_transfer_audit import CONTINUATIONS, complete_battle


DRAFT_PEERS = ("champion", "hybrid", "pairwise", "linear")


def collect(args, cards, roots):
    configure_torch()
    architecture = read(args.parent / "config.json")["network"]
    parent = PreviewOutcome(**architecture).eval()
    parent.load_state_dict(torch.load(args.parent / "state_dict.pt", map_location="cpu", weights_only=True))
    rows, counts = [], Counter()
    with ExitStack() as stack:
        experiment = Coverage(stack, cards)
        profiles = experiment.profiles
        space = CardSpace(cards, profiles)
        engine = stack.enter_context(Showdown())
        abra = stack.enter_context(AbraEngine(args.abra_source))
        for root in roots:
            pool, first, seed = sample_game(cards, root)
            actor, enemy = SEATS if root % 2 == 0 else SEATS[::-1]
            rng = Random(f"opening-population-v1/{root}")
            rival = DRAFT_PEERS[(root // 2) % len(DRAFT_PEERS)]
            bundle = DraftBundles(experiment, review_picks=(2, 4, 6, 8))

            def pick(seat, decision):
                if seat != actor:
                    return experiment.choose(decision, rival)
                return bundle(decision) if (root // 8) % 2 else experiment.choose(decision, "champion")

            rosters = _draft(pool, first, pick)
            views = preview_snapshot(rosters, seed, engine)
            ranked = {seat: tactical_actions(views[seat]) for seat in SEATS}
            ours, _ = candidates(views[actor], space, parent, ranked[enemy][:4], rng, SHAPE[0])
            theirs, _ = candidates(views[enemy], space, parent, ranked[actor][:4], rng, SHAPE[1])
            if (len(ours), len(theirs)) != SHAPE:
                raise ValueError("Preview candidate generation produced an incomplete legal grid")
            teams = [encode_team(space, views[actor].observation, flag) for flag in ("team", "opponent_team")]
            roles, traits = encode_rows(space, teams, [encode_action(space, choice) for choice in ours],
                                        [encode_action(space, choice) for choice in theirs])
            draws = [[rng.randrange(65536) for _ in range(4)] for _ in CONTINUATIONS]
            values = []
            for mine in ours:
                for reply in theirs:
                    lineups = {actor: mine, enemy: reply}
                    values.append([complete_battle(engine, rosters, draw, actor, lineups, family,
                                                   cards, profiles, args, abra)
                                   for draw, family in zip(draws, CONTINUATIONS, strict=True)])
            rows.extend((root, teams, role, feature, np.mean(outcomes), outcomes)
                        for role, feature, outcomes in zip(roles, traits, values, strict=True))
            counts[rival] += 1
            counts["bundle_changes"] += bundle.counts["changed"]
            counts["terminal_battles"] += len(values) * len(CONTINUATIONS)
    fields = ("root", "teams", "roles", "features", "target", "continuation_labels")
    array = dict(zip(fields, map(np.asarray, zip(*rows, strict=True)), strict=True))
    np.savez_compressed(args.data / f"{roots[0]}.npz", **array)
    return counts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "data", "output", "abra-source", "parser-source", "parser-runtime"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("seed", "pools", "workers", "epochs"):
        cli.add_argument(f"--{name}", type=int, required=True)
    cli.add_argument("--prior-workspace", action="append", type=Path, default=[])
    args = cli.parse_args()
    if args.data.exists() or args.output.exists() or min(args.pools, args.workers, args.epochs) < 1:
        cli.error("Use fresh output paths and positive run sizes")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pools))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(roots) or any(
        not used_pools(cards, workspace).isdisjoint(pools.values()) for workspace in (Path("."), *args.prior_workspace)
    ):
        raise ValueError("Preview training requires distinct new course pools")
    if read(args.parent / "config.json")["catalog"] != fingerprint(cards):
        raise ValueError("Lineup model and training card catalog differ")
    status = fingerprints(args.abra_source, args.parser_source, args.parser_runtime)
    package = Path(__file__).parents[1]
    core = [Path(__file__), Path(__file__).with_name("preview_transfer_audit.py"), CATALOG,
            *(package / name for name in ("draft_coverage.py", "draft_bundles.py", "roster.py", "draft_last_pick.py",
                                          "sim.py", "showdown.cjs", "battle_value.py", "combination_preview.py",
                                          "research_learn80/preview_population.py",
                                          "research_learn80/preview_outcome.py"))]
    core.extend(path / name for path in (args.parent, ATTENTION, BASELINE, PAIRWISE, PREDICTOR)
                for name in ("config.json", "state_dict.pt"))
    checks = {str(path): sha256(path.read_bytes()).hexdigest() for path in core}
    save(args.data / "pools.json", {"pools": pools, "catalog": fingerprint(cards), "source": checks,
         "abra": status, "draft_peers": DRAFT_PEERS, "continuations": CONTINUATIONS,
         "stage": "training and internal validation"})
    began = perf_counter()
    totals = Counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        jobs = [workers.submit(collect, args, cards, roots[i:i + 12]) for i in range(0, len(roots), 12)]
        for job in as_completed(jobs):
            totals.update(job.result())
            print(dict(totals), flush=True)
    if (fingerprints(args.abra_source, args.parser_source, args.parser_runtime) != status
        or any(sha256(path.read_bytes()).hexdigest() != checks[str(path)] for path in core)):
        raise RuntimeError("Training sources changed while generating the opening population")
    report = {"counts": dict(totals), "seconds": perf_counter() - began}
    save(args.data / "completed.json", report)
    fit(args, report, sorted(args.data.glob("*.npz")))


if __name__ == "__main__":
    main()
