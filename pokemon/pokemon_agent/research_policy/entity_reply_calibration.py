"""Measure published-history reply probabilities on full development replays."""

import argparse
from collections import Counter, defaultdict
from math import log
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from ..draft_last_pick import mean_ci
from ..draft_league import parallel, read, save
from ..draft_leaf import CATALOG
from ..planning_refine import mix_replies
from ..search import _key
from . import entity_reply_prior, response_coverage
from .terminal_gate_audit import digest


SMOOTH = .03
WIDTHS = (4, 7)


def score(target, worlds):
    result = {}
    for name in ("original", "learned"):
        mass = sum(world["weight"] * scores[target] for world in worlds
                   if (scores := world[name]) and target in scores)
        scale = sum(world["weight"] for world in worlds)
        uniform = sum(world["weight"] / len(world["legal"]) for world in worlds if target in world["legal"])
        if uniform:
            probability = ((1 - SMOOTH) * mass + SMOOTH * uniform) / scale
            result[f"{name}_nll"] = -log(probability)
        for width in WIDTHS:
            result[f"{name}_cover{width}"] = any(target in world[f"{name}_top"][:width] for world in worlds)
    return result


def collect(games, cards, args):
    model = entity_reply_prior.PublicEntityReplies(args.checkpoint, args.source, args.runtime, CATALOG, cards)
    baseline = response_coverage.ObservedProxy.forecast
    assessor, observer = response_coverage.assess, response_coverage.observe_moves
    captures, counts = [], Counter()

    def forecast(proxy, enemy, foe, rosters, view, log, deadline):
        distributions = baseline(proxy, enemy, foe, rosters, view, log, deadline)
        start = perf_counter()
        try:
            predicted, mass = model.forecast(enemy, foe, rosters[foe], view, log)
        except (ValueError, KeyError, RuntimeError, IndexError, StopIteration):
            counts["projection_errors"] += 1
            predicted, mass = {}, 0.
        counts["model_worlds"] += 1
        counts["accepted_worlds"] += bool(predicted)
        counts["projected_mass_basis_points"] += round(mass * 10000)
        counts["model_us"] += round((perf_counter() - start) * 1e6)
        captures.append((enemy, predicted))
        return distributions

    def compare(planner, *inputs):
        captures.clear()
        worlds = assessor(planner, *inputs)
        for world, (enemy, predicted) in zip(worlds, captures, strict=True):
            distributions = world["experts"]
            weights = planner._expert_weights(distributions)
            original = Counter()
            for name, distribution in distributions.items():
                for action, probability in distribution.items():
                    original[action] += weights[name] * probability
            learned = original
            if predicted:
                share = entity_reply_prior.PRIOR_SHARE
                learned = {key: (1 - share) * original[key] + share * predicted.get(key, 0.)
                           for key in world["legal"]}
            top, _ = mix_replies(enemy, (), (), [learned.get(_key(action), 0.) for action in enemy.actions], 1., limit=7)
            original_top = [key for key in world["replies"]["current"] if original.get(key, 0.) > 0.]
            learned_top = [key for key in map(_key, top) if learned.get(key, 0.) > 0.]
            world.update(original=original, learned=learned, original_top=original_top, learned_top=learned_top)
        return worlds

    def record(rows, root, rival, turn, actual, worlds, arms):
        observer(rows, root, rival, turn, actual, worlds, arms)
        rows[-1].update(score(_key(actual), worlds))

    args.reply_net = args.full_legal_reply_net = args.abra_source = None
    args.guard = args.matrix = args.model_risk = False
    with (patch.object(response_coverage.ObservedProxy, "forecast", forecast),
          patch.object(response_coverage, "assess", compare),
          patch.object(response_coverage, "observe_moves", record)):
        rows, counts_replay = response_coverage.run(games, cards, args, ("current",))
    return rows, counts + counts_replay


def summarize(rows):
    rivals = sorted({row["rival"] for row in rows})
    result = {}
    for rival in (*rivals, "all"):
        group = [row for row in rows if "original_nll" in row and (rival == "all" or row["rival"] == rival)]
        if not group:
            continue
        scores = {}
        for key in ("nll", "cover4", "cover7"):
            a, b = f"original_{key}", f"learned_{key}"
            by_pool = defaultdict(list)
            for row in group:
                by_pool[row["root"]].append(float(row[b]) - float(row[a]))
            pool_deltas = [mean(values) for values in by_pool.values()]
            scores[key] = {"original": mean(row[a] for row in group), "learned": mean(row[b] for row in group),
                           "paired_difference": mean(pool_deltas), "pool_ci95": mean_ci(pool_deltas)}
        result[rival] = {"positions": len(group), "pools": len(by_pool), "metrics": scores}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("ace-trainer", "checkpoint", "source", "runtime", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--traces", type=Path, nargs="+", required=True)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    if args.output.exists() or args.workers < 1:
        cli.error("Use a fresh output directory and positive worker count")
    cards = read(CATALOG)
    games, manifests, notes = response_coverage.development_games(args.traces, cards)
    paths = [Path(__file__), args.checkpoint, args.checkpoint.parent / "config.json",
             Path(entity_reply_prior.__file__), Path(response_coverage.__file__)]
    lock = {str(path): digest(path) for path in paths}
    save(args.output / "registration.json", {"trace_sources": manifests, "notes": notes, "sha256": lock,
         "scope": "replayed development positions, plain Search85, fixed expert share, no outcome changes",
         "expert_share": entity_reply_prior.PRIOR_SHARE, "uniform_smoothing": SMOOTH, "api_cost_usd": 0})
    start = perf_counter()
    rows, counts = [], Counter()
    for batch, partial in parallel(collect, games, args.workers, cards, args):
        rows.extend(batch)
        counts.update(partial)
    if counts["games_replayed"] != len(games) or any(digest(Path(p)) != h for p, h in lock.items()):
        raise RuntimeError("Replay outcomes or registered inputs changed")
    report = summarize(rows)
    save(args.output / "audit.json", {"report": report, "counts": dict(counts), "rows": rows,
         "wall_seconds": perf_counter() - start})
    print(report, counts, flush=True)


if __name__ == "__main__":
    main()
