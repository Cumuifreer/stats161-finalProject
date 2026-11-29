"""Cross-check first-turn candidate pruning against fresh search draws."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from ..action_scout85 import ActionScout85
from ..battle_league import configure_torch
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..game import BATTLE
from ..lab85 import BASE, MODELS, digests
from ..lineup import index_cards
from ..planning_bench import configure_worker
from ..planning_refine import survivors
from ..public_planning import _diverse, _ordered
from ..reply_learning import LearnedReplies
from ..reply_lineup import ReplyLineup
from ..search import _key
from ..search85 import HypotheticalReplies, weighted_advantages
from ..sim import FORMAT, SEATS, Showdown, fingerprint
from ..tactics import load_card_profiles, tactical_actions, tactical_candidates
from ..wide85 import WideSearch85
from . import opening_world_screen
from .first_turn_crossover import game_rosters, replay
from .terminal_gate_audit import digest
from .terminal_panel import views
from .terminal_replay import development_games


CHECK_DRAWS = 4


def screen(planner, decision, seat, evidence, pool, true_seed):
    turn, events = decision.observation["turn"], evidence["events"]
    foe = next(who for who in SEATS if who != seat)
    rosters = {seat: planner.our_roster, foe: planner.joint.history.opponent_roster}
    coarse = tactical_actions(decision)
    ranked = [action for action, _ in planner.joint.rank(decision, tactical_candidates(decision, ranked=coarse))]
    learned = planner.scout.proposals(decision, planner.joint.history, events)
    proposals = planner._proposals(decision, seat, rosters, evidence)
    informed = tactical_actions(decision, card_profiles=planner.profiles)
    options = _diverse(_ordered(ranked[:1], proposals, learned, ranked[:4], informed[:5], ranked, informed, coarse), 49)
    legitimate = {_key(action) for action in decision.actions}
    worlds = []
    for i, (team, prior) in enumerate(planner._deployments(foe, events)[:planner.worlds]):
        result = planner._world(decision, seat, foe, evidence, rosters, team, i, legitimate, perf_counter() + 10.)
        if result is not None:
            worlds.append((result[0], prior))
    if not worlds or len(options) <= 18:
        return None

    baseline = Random(fingerprint(["public-planning-v1", seat, events]))
    audit = Random(fingerprint(["opening-screen-check-v1", pool, seat, events]))
    seeds = [[baseline.randrange(65536) for _ in range(4)]]
    check = [[audit.randrange(65536) for _ in range(4)] for _ in range(CHECK_DRAWS)]
    held = [[audit.randrange(65536) for _ in range(4)] for _ in range(CHECK_DRAWS)]
    if len({tuple(seed) for seed in seeds + check + held + [true_seed]}) != 2 * CHECK_DRAWS + 2:
        raise ValueError("Search and verification draws must be independent of the original Battle")
    branch_start = planner.counts["branches"]
    original = planner._wide_screen(worlds, seat, options, seeds, perf_counter() + 12., turn)
    old_branches = planner.counts["branches"] - branch_start
    branch_start = planner.counts["branches"]
    with opening_world_screen.attach(planner):
        candidate = planner._wide_screen(worlds, seat, options, seeds, perf_counter() + 12., turn)
    new_branches = planner.counts["branches"] - branch_start
    applied = planner.counts["opening_two_world_complete"] > 0
    if not applied or original is None or candidate is None:
        return None

    lists = []
    for scores in (original, candidate):
        selected = survivors(scores, 8)
        model_pick = next((i for proposal in learned for i, option in enumerate(options)
                           if proposal == option and i not in selected), None)
        if model_pick is not None and scores[model_pick] >= min(scores[i] for i in selected) - .45:
            selected.append(model_pick)
        lists.append(selected)
    union = list(dict.fromkeys(lists[0] + lists[1]))
    actions = [options[i] for i in union]

    def confirm(draws, actions):
        outputs = []
        for world, weight in worlds:
            values = planner._score(world, seat, actions, draws, perf_counter() + 12., 2)
            if values is None:
                raise RuntimeError("The independent verification did not finish")
            outputs.append((weight, values))
        return weighted_advantages(outputs)

    fit = dict(zip(union, confirm(check, actions), strict=True))
    final = [max(shortlist, key=fit.__getitem__) for shortlist in lists]
    targets = confirm(held, [options[i] for i in final])
    return {"replies_evaluated": [old_branches, new_branches], "screen_width": len(options),
            "shortlist_sizes": list(map(len, lists)), "shortlist_differs": set(lists[0]) != set(lists[1]),
            "second_world_share": worlds[1][1] / sum(weight for _, weight in worlds), "selected": final,
            "confirmation_delta": fit[final[1]] - fit[final[0]], "held_delta": targets[1] - targets[0]}


def collect(batch, cards, args):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    indexed = {card["card_id"]: card for card in cards}
    lineup = ReplyLineup(MODELS / "lineup-belief.json", cards, profiles)
    scout = ActionScout85(args.scout, cards, profiles)
    learned = LearnedReplies(MODELS / "reply", profiles)
    samples, counts = [], Counter()
    with ExitStack() as stack:
        live = stack.enter_context(Showdown())
        simulated = stack.enter_context(Showdown(public_search=True))
        configure_worker(simulated, cards, MODELS / "value-v2.json")
        proxy = HypotheticalReplies(stack, args.ace_trainer, index_cards(cards))
        for _, root, pool, rival, game in batch:
            actor = game["actor"]
            planner = WideSearch85(profiles, simulated, proxy=proxy, learned=learned,
                                   lineup_model=lineup, scout=scout, **BASE)
            reply = live.call("start", format=FORMAT, seed=game["battle_seed"], rosters=game_rosters(indexed, game),
                              search_seats=[actor], proxy_seats=[actor], proposal_seats=[actor])
            for seat, (decision, _) in views(reply).items():
                action = decision.validate(game["lineups"][seat])
                if seat == actor:
                    planner.observe_preview(decision, action)
                reply = live.call("choose", seat=seat, action=action)
            decision, observed = views(reply)[actor]
            if decision.phase != BATTLE or decision.observation["turn"] != 1:
                raise RuntimeError("The archived opening did not reconstruct")
            planner.joint.observe(decision)
            sample = screen(planner, decision, actor, observed["search"], pool, game["battle_seed"])
            if sample:
                samples.append({"root": root, "opponent": rival, "actor": actor, **sample})
            replay(live, reply, game)
            counts["replayed"] += 1
    return samples, counts


def summarize(rows):
    result = {}
    for rival in (*sorted({row["opponent"] for row in rows}), "all"):
        sample = [row for row in rows if rival == "all" or row["opponent"] == rival]
        pools = defaultdict(list)
        for row in sample:
            pools[row["root"]].append(row["held_delta"])
        loss = [mean(value) for value in pools.values()]
        result[rival] = {"positions": len(sample), "pools": len(pools), "alternative_menus": sum(row["shortlist_differs"] for row in sample),
                         "changed": sum(len(set(row["selected"])) == 2 for row in sample), "held_mean_value_delta": mean(loss),
                         "held_ci95": mean_ci(loss), "branches": [sum(row["replies_evaluated"][i] for row in sample) for i in (0, 1)]}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("ace-trainer", "scout", "output"):
        cli.add_argument(f"--{flag}", required=True, type=Path)
    cli.add_argument("--traces", required=True, nargs="+", type=Path)
    cli.add_argument("--workers", default=6, type=int)
    args = cli.parse_args()
    if args.output.exists() or args.workers < 1:
        cli.error("Use a fresh diagnostic path and at least one worker")
    cards = read(CATALOG)
    games, sources, notes = development_games(args.traces, cards)
    paths = (Path(__file__), Path(opening_world_screen.__file__), Path("pokemon_agent/wide85.py"),
             args.scout / "config.json", args.scout / "state_dict.pt")
    inputs = {str(path): digest(path) for path in paths}
    tree = digests(args.ace_trainer)
    save(args.output / "registration.json", {"trace_sources": sources, "notes": notes, "files": inputs, "tree": tree,
         "stage": "development replay diagnostic", "check_draws_per_split": CHECK_DRAWS, "api_cost_usd": 0})
    start = perf_counter()
    rows, counts = [], Counter()
    for batch, totals in parallel(collect, games, args.workers, cards, args):
        rows.extend(batch)
        counts.update(totals)
        print(f"Replayed {counts['replayed']}/{len(games)} full matches; {len(rows)} eligible screens", flush=True)
    if any(digest(Path(name)) != value for name, value in inputs.items()) or digests(args.ace_trainer) != tree:
        raise RuntimeError("A registered search input changed")
    if counts["replayed"] != len(games) or not rows:
        raise RuntimeError("No qualifying opening screens or a replay was missed")
    report = summarize(rows)
    save(args.output / "audit.json", {"report": report, "rows": rows, "counts": counts, "wall_seconds": perf_counter() - start})
    print(report, flush=True)


if __name__ == "__main__":
    main()
