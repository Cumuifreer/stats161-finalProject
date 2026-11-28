"""Profile complete Preview decisions on registered development rosters."""

import argparse
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import torch

from ..combination_preview import preview_snapshot
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..lineup import index_cards
from ..planning_preview import diverse_deployments
from ..preview85 import reverse_view
from ..sim import SEATS, Showdown
from ..tactics import tactical_actions
from .native_preview_search import MAX_SECONDS, NativePreviewReview, lock


def run(args):
    if args.output.exists() or args.cases < 1:
        raise ValueError("Use a fresh output and positive case count")
    variants = [(device, backend, int(threads)) for device, backend, threads in args.variant]
    if any(threads < 1 or backend not in ("serial", "batch") for _, backend, threads in variants):
        raise ValueError("Choose valid thread counts and rollout backends")
    tag = [f"{device}-{backend}-{threads}" for device, backend, threads in variants]
    if len(set(tag)) != len(tag):
        raise ValueError("Duplicate profile variant")
    cards = read(CATALOG)
    indexed = index_cards(cards)
    by_id = {card["card_id"]: card for card in cards}
    matches = read(args.reference)["records"]["frozen"]
    sample = [(pool, game) for pool, rivals in sorted(matches.items())
              for _, cases in sorted(rivals.items()) for game in cases][:args.cases]
    if len(sample) != args.cases:
        raise ValueError("Development reference has too few rosters")
    requests = []
    with Showdown() as engine:
        for pool, game in sample:
            seat = game["actor"]
            rosters = {s: [by_id[card] for card in game["roster"][s]] for s in SEATS}
            decision = preview_snapshot(rosters, game["battle_seed"], engine)[seat]
            ranked = tactical_actions(reverse_view(decision, indexed))
            forecast = [(reply, .2) for reply in diverse_deployments(ranked, ranked[0], 10)]
            requests.append((f"{pool}/{game['opponent']}/{seat}", decision, game["lineups"][seat], forecast))
    reviewers = {}
    outcomes = {key: {} for key in tag}
    for key, (device, backend, threads) in zip(tag, variants, strict=True):
        torch.set_num_threads(threads)
        reviewers[key] = NativePreviewReview(args.source, args.runtime, indexed, device, backend)
    for i, (name, decision, anchor, forecast) in enumerate(requests):
        # Rotate execution order across cases to reduce process-load ordering bias.
        for offset in range(len(tag)):
            j = (i + offset) % len(tag)
            key, (_, _, threads) = tag[j], variants[j]
            torch.set_num_threads(threads)
            review = reviewers[key]
            start = perf_counter()
            selected = review(decision, anchor, forecast, start + MAX_SECONDS)
            row = {"lineup": decision.validate(selected), "seconds": perf_counter() - start,
                   "counts": dict(review.counts), "confirmation": review.selection}
            outcomes[key][name] = row
        print(name, {key: round(outcomes[key][name]["seconds"], 3) for key in tag}, flush=True)
    with args.reference.open("rb") as stream:
        reference = file_digest(stream, "sha256").hexdigest()
    agreement = {}
    for key in tag[1:]:
        actual = [(a, outcomes[key][name]) for name, a in outcomes[tag[0]].items()]
        pairs = [(a, b) for a, b in actual if all(row["counts"].get("native_preview_screened")
                 and not row["counts"].get("native_preview_budget") for row in (a, b))]
        agreement[key] = {"complete": len(pairs), "identical": sum(a["lineup"] == b["lineup"] and
                           a["confirmation"] == b["confirmation"] for a, b in pairs)}
    save(args.output, {"cases": len(requests), "source_sha256": reference, "devices": outcomes,
         "lock": {key: lock(args.source, mode) for key, (_, mode, _) in zip(tag, variants, strict=True)},
         "agreement_against_first": agreement, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("source", "runtime", "reference", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--variant", action="append", nargs=3, required=True, metavar=("DEVICE", "BACKEND", "THREADS"))
    run(parser.parse_args())
