"""Replay complete development matches and cross only the first Battle choices."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from ..battle_league import configure_torch
from ..battle_value import opponent
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..game import BATTLE, PREVIEW
from ..sim import FORMAT, SEATS, Showdown
from ..tactics import load_card_profiles
from .terminal_gate_audit import digest
from .terminal_panel import advance, terminal, views, winning_value
from .terminal_replay import development_games


ARMS = ("recorded", "own-forecast", "foe-forecast", "both-forecast")
STYLES = (("forecast-replies", "joint"), ("joint", "forecast-replies"))


def game_rosters(cards, game):
    return {seat: [cards[card] for card in game["roster"][seat]] for seat in SEATS}


def first_turn(engine, reply, game, profiles):
    actor = game["actor"]
    policies = {seat: opponent(profiles, "forecast-replies") for seat in SEATS}
    for seat, (decision, _) in views(reply).items():
        if decision.phase != PREVIEW:
            raise ValueError("The first request must be Preview")
        policies[seat].observe(decision)
        reply = engine.call("choose", seat=seat, action=decision.validate(game["lineups"][seat]))
    opening = views(reply)
    if set(opening) != set(SEATS) or any(decision.phase != BATTLE or decision.observation["turn"] != 1
                                        for decision, _ in opening.values()):
        raise ValueError("Expected both original first-turn decisions")
    alternative = {seat: opening[seat][0].validate(policy(opening[seat][0])) for seat, policy in policies.items()}
    first = {event["seat"]: event["action"] for event in game["trace"][:2]}
    if set(first) != set(SEATS) or any(event["turn"] != 1 for event in game["trace"][:2]):
        raise ValueError("Original first-turn actions are unavailable")
    choices = {name: {seat: opening[seat][0].validate(
        alternative[seat] if name == "both-forecast" or name == ("own-forecast" if seat == actor else "foe-forecast")
        else first[seat]) for seat in SEATS} for name in ARMS}
    return reply, choices


def counterfactual(engine, start, choices, preview, profiles, focal, styles, seed):
    reply = engine.call("label_restore", seed=seed)
    if reply != start:
        raise RuntimeError("The independent draw changed observable starting requests")
    enemy = next(seat for seat in SEATS if seat != focal)
    policies = {seat: opponent(profiles, style) for seat, style in zip((focal, enemy), styles, strict=True)}
    for seat, (decision, _) in views(reply).items():
        policy = policies[seat]
        policy.observe(preview[seat])
        policy.observe(decision)
        policy.record(decision, choices[seat])
        reply = engine.call("choose", seat=seat, action=decision.validate(choices[seat]))
    for _ in range(8):
        pending = views(reply)
        if reply["ended"] or any(d.observation["turn"] > 1 for d, _ in pending.values()):
            break
        if not pending:
            raise RuntimeError("A running continuation has no requests")
        reply = advance(engine, reply, policies)
    else:
        raise RuntimeError("First-turn replacements did not resolve")
    own_loss = enemy_loss = None
    if not reply["ended"]:
        for index, seat in enumerate((focal, enemy)):
            if seat in pending:
                raw = pending[seat][1]["raw"]
                loss = 4 - sum(bool(mon) for mon in raw["active_pokemon"] + raw["team"])
                if index == 0:
                    own_loss = loss
                else:
                    enemy_loss = loss
    winner = terminal(engine, reply, policies, None)
    return (winning_value(winner, focal), own_loss, enemy_loss)


def replay(engine, initial, game):
    reply = initial
    moves = iter(game["trace"])
    for _ in range(500):
        if reply["ended"]:
            break
        pending = views(reply)
        if not pending:
            raise RuntimeError("Original trace did not request a legal decision")
        for seat, (decision, _) in pending.items():
            step = next(moves)
            if (step["seat"], step["turn"]) != (seat, decision.observation["turn"]):
                raise RuntimeError("Original Battle request drifted")
            reply = engine.call("choose", seat=seat, action=decision.validate(step["action"]))
    if not reply["ended"] or reply["winner"] != game["winner"] or next(moves, None) is not None:
        raise RuntimeError("Original development match could not be verified")


def collect(jobs, cards, draws):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    indexed = {card["card_id"]: card for card in cards}
    results = []
    with Showdown(counterfactual_labels=True) as engine:
        for _, root, pool, rival, game in jobs:
            rosters = game_rosters(indexed, game)
            reply = engine.call("start", format=FORMAT, rosters=rosters, seed=game["battle_seed"])
            preview = {seat: decision for seat, (decision, _) in views(reply).items()}
            original, choices = first_turn(engine, reply, game, profiles)
            if engine.call("label_root") != original:
                raise RuntimeError("Saved opening changes current requests")
            actor = game["actor"]
            rng = Random(f"first-turn-factors/{pool}/{rival}/{actor}")
            seeds = [[rng.randrange(65536) for _ in range(4)] for _ in range(draws)]
            if len({tuple(seed) for seed in seeds}) != draws or game["battle_seed"] in seeds:
                raise ValueError("Continuation draws must differ from the real path")
            outcomes, cache = {}, {}
            for name, actions in choices.items():
                key = repr(actions)
                if key not in cache:
                    cache[key] = [[counterfactual(engine, original, actions, preview, profiles, actor, style, seed)
                                   for seed in seeds] for style in STYLES]
                outcomes[name] = cache[key]
            restored = engine.call("label_restore")
            if restored != original:
                raise RuntimeError("No faithful restoration for the recorded match")
            replay(engine, restored, game)
            results.append({"root": int(root), "rival": rival, "actor": actor, "choices": choices, "outcomes": outcomes,
                           "real_winner": game["winner"], "first_observed_faint": game["first_observed_faint"],
                           "rollouts": len(cache) * len(STYLES) * draws})
    return results


def summarize(rows):
    buckets = {name: [] for name in {row["rival"] for row in rows}}
    for row in rows:
        buckets[row["rival"]].append(row)
    result = {}
    for rival, examples in sorted(buckets.items()):
        pools = defaultdict(list)
        for item in examples:
            pools[item["root"]].append(item)
        actual = Counter()
        wins = Counter()
        for item in examples:
            faint = item["first_observed_faint"]
            label = "none" if faint is None else "own" if faint[0] == item["actor"] else "both" if faint[0] == "both" else "enemy"
            actual[label] += 1
            wins[label] += item["actor"] == item["real_winner"]
            if faint is not None and faint[1] <= 2:
                actual["opening_" + label] += 1
                wins["opening_" + label] += item["actor"] == item["real_winner"]
        contrasts = {}
        for arm in (*ARMS[1:], "interaction"):
            per_pool = []
            for games in pools.values():
                comparisons = []
                for game in games:
                    evaluations = game["outcomes"]
                    margins = {name: mean(sample[0] for style in series for sample in style)
                               for name, series in evaluations.items()}
                    comparisons.append((margins["both-forecast"] - margins["own-forecast"] -
                                        margins["foe-forecast"] + margins["recorded"]) if arm == "interaction"
                                       else margins[arm] - margins["recorded"])
                per_pool.append(mean(comparisons))
            effect = {"delta": mean(per_pool), "ci95": mean_ci(per_pool)}
            if arm != "interaction":
                effect["changed"] = sum(item["choices"][arm] != item["choices"]["recorded"] for item in examples)
            contrasts[arm] = effect
        result[rival] = {"positions": len(examples), "pools": len(pools), "faints": dict(actual),
                         "real_wins_by_faint": dict(wins), "paired": contrasts}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=5, type=int)
    parser.add_argument("--draws", default=4, type=int)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1 or args.draws < 2:
        parser.error("Use a new diagnostic directory, positive workers and independent draws")
    cards = read(CATALOG)
    jobs, sources, notes = development_games(args.trace, cards)
    files = (Path(__file__), Path("pokemon_agent/showdown.cjs"), Path("pokemon_agent/battle_value.py"),
             Path("pokemon_agent/joint.py"), Path("pokemon_agent/research_policy/terminal_panel.py"))
    locked = {str(path): digest(path) for path in files}
    save(args.output / "registration.json", {"development_sources": sources, "trace_coverage": notes, "files": locked,
         "arms": ARMS, "roll_in": STYLES, "seeds_per_continuation": args.draws, "api_cost_usd": 0})
    rows = []
    start = perf_counter()
    for part in parallel(collect, jobs, args.workers, cards, args.draws):
        rows.extend(part)
        print(f"{len(rows)}/{len(jobs)} verified opening traces", flush=True)
    if len(rows) != len(jobs) or any(digest(Path(name)) != expected for name, expected in locked.items()):
        raise RuntimeError("Opening study outputs or inputs changed")
    if any(digest(Path(root) / name) != value for root, files in sources.items() for name, value in files.items()):
        raise RuntimeError("Source opening traces changed")
    report = summarize(rows)
    save(args.output / "audit.json", {"rows": rows, "report": report, "verified": len(rows),
         "rollouts": sum(row["rollouts"] for row in rows), "wall_seconds": perf_counter() - start})
    print(report, flush=True)


if __name__ == "__main__":
    main()
