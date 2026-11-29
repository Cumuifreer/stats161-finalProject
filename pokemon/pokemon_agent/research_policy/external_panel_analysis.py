"""Summarize a completed external panel without reopening opponents or making API calls."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from ..draft_league import read, save
from ..research_ai85.providers import FLASH, JEV, PRO
from .external_panel import ARMS, REMOTE


def bootstrap_ranks(grid, index):
    """Rank by difficulty for the frozen agent, giving tied conditions the same rank."""
    rng = np.random.default_rng(92881)
    draws = rng.integers(0, grid.shape[1], (12000, grid.shape[1]))
    average = grid[:, draws, 0].mean(2)
    ranks = 1 + (average[:, None] < average[None, :]).sum(0)
    return dict(zip(index, np.quantile(ranks, [.025, .975], axis=1, method="nearest").T.tolist(), strict=True))


def totals(records):
    grouped = {}
    for side, calls in records.items():
        usage = {}
        for model in (JEV, FLASH, PRO):
            rows = [row for row in calls if row["model_requested"] == model]
            if not rows:
                continue
            peak = priced = 0.
            for row in rows:
                price = row.get("peak_usd", 0.)
                peak += price
                timestamp = datetime.fromisoformat(row["utc"])
                off_peak = timestamp.weekday() >= 5 or timestamp.hour not in (1, 2, 3, 6, 7, 8, 9)
                priced += price * (.5 if model in (FLASH, PRO) and off_peak else 1.)
            usage[model] = {"attempts": len(rows), "outcomes": dict(Counter(row["outcome"] for row in rows)),
                            "metered_responses": sum("peak_usd" in row for row in rows),
                            "input_cache_hit": sum(row.get("input_hit") or 0 for row in rows),
                            "input_uncached": sum(row.get("input_miss") or 0 for row in rows),
                            "output": sum(row.get("output") or 0 for row in rows),
                            "estimated_usd_with_time_band": priced, "estimated_peak_usd": peak,
                            "measured_rank_or_choice_changes": sum(bool(row.get("changed", row.get("nondefault",
                                                                              row.get("reordered", False)))) for row in rows)}
        grouped[side] = usage
    return grouped


def run(path):
    report, registration = read(path / "report.json"), read(path / "registration.json")
    if registration["pilot"] or len(registration["opponents"]) != len(report["opponents"]):
        raise ValueError("Use only completed preregistered scores")
    names = registration["opponents"]
    roots = sorted(registration["pools"], key=int)
    grid = np.empty((len(names), len(roots), len(ARMS)))
    api = {side: [] for side in ("candidate_api", "opponent_api")}
    turns_on_loss = {}
    for i, name in enumerate(names):
        losses = {arm: Counter() for arm in ARMS}
        for k, root in enumerate(roots):
            row = read(path / "batches" / f"{name}-{root}.json")
            if row["name"] != name or row["seed"] != int(root):
                raise ValueError("A saved batch does not match the panel registration")
            for j, arm in enumerate(ARMS):
                games = row["arms"][arm]
                if len(games) != 2 or {game["actor"] for game in games} != {"p1", "p2"}:
                    raise ValueError("A saved batch is not a complete seat pair")
                grid[i, k, j] = sum(game["actor"] == game["winner"] for game in games) / 2
                for game in games:
                    for side in api:
                        api[side].extend(game.get(side, ()))
                    if game["winner"] is not None and game["actor"] != game["winner"]:
                        faint = game["first_observed_faint"]
                        category = ("not_observed" if faint is None else "both" if faint[0] == "both"
                                    else "own_first" if faint[0] == game["actor"] else "opponent_first")
                        losses[arm][category] += 1
        turns_on_loss[name] = dict(losses)
    if report["games"] != grid.size * 2:
        raise ValueError("Unexpected full-game count")
    rank_ci = bootstrap_ranks(grid, names)
    rate = grid.mean(1)
    ranking = [{"rank": 1 + int((rate[:, 0] < rate[i, 0]).sum()), "opponent": names[i],
                "frozen": float(rate[i, 0]), "assisted": float(rate[i, 1]),
                "frozen_rank_bootstrap_95": rank_ci[names[i]]} for i in np.argsort(rate[:, 0], kind="stable")]
    primary = report["primary_per_family"]
    retained = [name for name in primary if all(report["opponents"][name][arm]["provider_qualified"] for arm in ARMS)]
    rng = np.random.default_rng(87203)
    draws = rng.integers(0, len(roots), (12000, len(roots)))
    groups = {"all_qualified": retained, "remote_model": [n for n in retained if n in REMOTE],
              "offline_policy": [n for n in retained if n not in REMOTE]}
    qualification = {}
    for group, peers in groups.items():
        if not peers:
            continue
        by_pool = grid[[names.index(name) for name in peers]].mean(0)
        boot = by_pool[draws].mean(1)
        qualification[group] = {"families": peers, "rates": by_pool.mean(0).tolist(),
                                "ci95": np.quantile(boot, [.025, .975], axis=0).T.tolist(),
                                "delta_ci95": np.quantile(boot[:, 1] - boot[:, 0], [.025, .975]).tolist()}
    ratios = {name: grid[[names.index(n) for n in retained if n != name]].mean((0, 1)).tolist()
              for name in retained} if len(retained) > 1 else {}
    save(path / "analysis.json", {"ranking_against_frozen": ranking, "total_usage": totals(api),
                                  "lost_games_first_faint": turns_on_loss,
                                  "service_qualified_primary": qualification, "leave_one_family_out": ratios})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
