"""Test action preferences under public-search versus tactical terminal continuations."""

import argparse
from collections import Counter
from math import tanh
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from ..battle_league import configure_torch, load_model
from ..battle_value import opponent
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..game import BATTLE, PREVIEW
from ..joint import BattleHistory, JointPolicy
from ..lab85 import MODELS
from ..planning_bench import configure_worker
from ..public_planning import PublicPlanner
from ..reply_lineup import ReplyLineup
from ..sim import FORMAT, SEATS, Showdown
from ..tactics import load_card_profiles
from .legal_values import LegalActionValues
from .terminal_gate_audit import digest, estimate, model_identity
from .terminal_panel import public_log, remove_reset_marker, views, winning_value
from .terminal_replay import WINDOWS, development_games


ACTIVE_EVENTS = frozenset(
    "turn switch drag replace swap move cant faint -damage -heal -sethp -status -curestatus -cureteam "
    "-item -enditem -start -end -singleturn -singlemove detailschange -formechange -transform "
    "-terastallize -ability -endability upkeep -weather -fieldstart -fieldend -sidestart -sideend".split()
)
SEARCH_TURNS = 2
SEARCH_BUDGET = .55
CONFIDENCE = .08
CONTINUATIONS = ("joint", "public-search")
NOMINATIONS = ("frozen", "joint", "parent", "terminal", "terminal-confident")


def search_evidence(view):
    packet = view["pivot"]
    request = packet["request"]
    lines = public_log(packet["protocol_log"])
    events = [line for line in lines if line.startswith("|") and line.split("|", 2)[1] in ACTIVE_EVENTS]
    return {"events": events, "force_switch": any(request.get("forceSwitch", ())),
            "own_pp": [{move["id"]: move["pp"] for move in (slot or {}).get("moves", ())}
                       for slot in request.get("active", ())]}


def terminal(engine, first, actor, anchor, policies, planner):
    reply, remaining = first, SEARCH_TURNS
    for index in range(500):
        if reply["ended"]:
            return reply["winner"]
        for seat, (decision, view) in views(reply).items():
            policy = policies[seat]
            if index == 0 and seat == actor:
                policy.observe(decision)
                action = anchor
                policy.record(decision, action)
            elif seat == actor and planner is not None and remaining and len(decision.actions) > 1:
                evidence = search_evidence(view)
                action = planner(decision, seat, evidence)
                remaining -= 1
            else:
                action = policy(decision)
            reply = engine.call("choose", seat=seat, action=decision.validate(action))
    raise RuntimeError("Branch exceeded 500 decisions")


def compare(engine, worker, profiles, lineups, reply, actor, preview, histories, options, seeds, counts):
    saved = engine.call("label_root")
    if saved != reply:
        raise RuntimeError("Recording the label root changed its legal view")
    enemy = next(seat for seat in SEATS if seat != actor)
    result = []
    for action in options:
        row = []
        for continuation in CONTINUATIONS:
            scores = []
            for seed in seeds:
                branch = engine.call("label_restore", seed=seed)
                if remove_reset_marker(branch) != saved:
                    raise RuntimeError("Restoration changed the legal view or exposed reset information")
                planner = None
                if continuation == "public-search":
                    planner = PublicPlanner(profiles, worker, worlds=1, samples=1, candidate_limit=7,
                                            min_edge=.06, interaction=True, lineup_model=lineups,
                                            move_budget=SEARCH_BUDGET)
                    planner.observe_preview(*preview)
                policies = {actor: planner.joint if planner else JointPolicy(profiles),
                            enemy: opponent(profiles, "forecast-replies")}
                for seat, policy in policies.items():
                    policy.history = BattleHistory.from_snapshot(histories[seat])
                result_seat = terminal(engine, branch, actor, action, policies, planner)
                scores.append(winning_value(result_seat, actor))
                if planner:
                    counts.update({"search_" + key: value for key, value in planner.counts.items()})
                counts["branch_games"] += 1
            row.append(scores)
        result.append(row)
    if engine.call("label_restore") != saved:
        raise RuntimeError("The original Battle root did not restore")
    return result


def replay(engine, worker, profiles, lineups, card_index, models, assigned, draws, counts):
    _, root, pool, rival, game = assigned
    actor, trace = game["actor"], iter(game["trace"])
    policies = {seat: JointPolicy(profiles) for seat in SEATS}
    rosters = {seat: [card_index[name] for name in ids] for seat, ids in game["roster"].items()}
    evaluators = [LegalActionValues(profiles, model) for model in models]
    rng = Random(f"strong-continuation-v1/{pool}/{rival}/{actor}")
    reply = engine.call("start", format=FORMAT, rosters=rosters, seed=game["battle_seed"], pivot_seat=actor)
    preview, labeled, rows = None, set(), []
    for _ in range(500):
        if reply["ended"]:
            break
        if not reply["views"]:
            raise RuntimeError("Running game has no pending decisions")
        actions = {}
        for seat, (decision, view) in views(reply).items():
            policies[seat].observe(decision)
            if decision.phase == PREVIEW:
                action = decision.validate(game["lineups"][seat])
                if seat == actor:
                    preview = decision, action
            else:
                turn = decision.observation["turn"]
                event = next(trace, None)
                if decision.phase != BATTLE or not event or (event["seat"], event["turn"]) != (seat, turn):
                    raise ValueError(f"Archived actions drifted at {root}/{actor}/{rival}")
                action = decision.validate(event["action"])
                if seat == actor and len(decision.actions) > 1:
                    group = 0 if turn <= 2 else 1 if turn <= 5 else 2
                    joint = policies[seat].rank(decision)[0][0]
                    for evaluator in evaluators:
                        evaluator.prepare(decision, policies[seat].history)
                    if group not in labeled and not search_evidence(view)["force_switch"]:
                        named = [action, joint]
                        relative = []
                        for evaluator in evaluators:
                            menu = evaluator.menu
                            scores = evaluator.values(menu)
                            proposed = menu[max(range(len(menu)), key=scores.__getitem__)]
                            named.append(proposed)
                            value, reference = evaluator.values([proposed, action])
                            relative.append(tanh((value - reference) / 2))
                        named.append(named[-1] if relative[-1] >= CONFIDENCE else action)
                        options = []
                        for move in named:
                            if move not in options:
                                options.append(move)
                        seeds = [tuple(rng.randrange(65536) for _ in range(4)) for _ in range(draws)]
                        if len(set(seeds)) != draws or tuple(game["battle_seed"]) in seeds:
                            raise RuntimeError("Counterfactual seeds must be new and paired")
                        if len(options) > 1:
                            histories = {p: policy.history.snapshot() for p, policy in policies.items()}
                            results = compare(engine, worker, profiles, lineups, reply, actor, preview,
                                              histories, options, seeds, counts)
                            rows.append({"root": int(root), "rival": rival, "seat": actor, "turn": turn,
                                         "window": WINDOWS[group], "options": options,
                                         "nominations": dict(zip(NOMINATIONS, map(options.index, named), strict=True)),
                                         "margins": relative, "outcomes": results})
                            labeled.add(group)
                            counts[WINDOWS[group]] += 1
                        counts["all_agree"] += len(options) == 1
                    for evaluator in evaluators:
                        evaluator.remember(action)
            actions[seat] = decision, action
        # Keep both simultaneous requests pending while labeling an action.
        # The archived opponent choice is committed only on the original replay.
        for seat, (decision, action) in actions.items():
            policies[seat].record(decision, action)
            reply = engine.call("choose", seat=seat, action=action)
    if not reply["ended"] or reply["winner"] != game["winner"] or next(trace, None) is not None:
        raise ValueError(f"Original winner did not replay at {root}/{actor}/{rival}")
    counts["verified_games"] += 1
    return rows


def collect(jobs, cards, options):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    models = [load_model(path, cards) for path in (options.parent, options.terminal)]
    lineups = ReplyLineup(MODELS / "lineup-belief.json", cards, profiles)
    indexed = {card["card_id"]: card for card in cards}
    rows, counts = [], Counter()
    with Showdown(counterfactual_labels=True) as engine, Showdown(public_search=True) as worker:
        configure_worker(worker, cards, MODELS / "value-v2.json")
        for job in jobs:
            rows.extend(replay(engine, worker, profiles, lineups, indexed, models, job, options.draws, counts))
    return rows, counts


def summarize(rows):
    roots = np.asarray([row["root"] for row in rows])
    report = {}
    for name in NOMINATIONS[1:]:
        anchor, selection = [], []
        for row in rows:
            outcomes = np.asarray(row["outcomes"])
            a, b = row["nominations"]["frozen"], row["nominations"][name]
            selection.append(a != b)
            anchor.append(outcomes[b] - outcomes[a])
        differences, selected = np.asarray(anchor), np.asarray(selection)
        effects = differences.mean(axis=2)
        changed_sign = (effects[:, 0] * effects[:, 1] < 0).sum()
        report[name] = {style: estimate(roots, differences[:, index], selected)
                        for index, style in enumerate(CONTINUATIONS)}
        report[name].update({"sign_flips": int(changed_sign), "both_decisive": int((effects != 0).all(axis=1).sum()),
                             "effect_of_continuation": estimate(roots, differences[:, 1] - differences[:, 0], selected)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--terminal", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pools", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.workers, args.pools) < 1 or args.draws < 2:
        parser.error("Use fresh output, positive pools and workers, and at least two paired draws")
    cards = read(CATALOG)
    games, sources, _ = development_games([args.source], cards)
    pools = sorted({row[1] for row in games})
    selected = set(Random(args.seed).sample(pools, args.pools))
    jobs = [game for game in games if game[1] in selected]
    simulator = Path(__file__).parents[1]
    research_inputs = [simulator / name for name in ("sim.py", "showdown.cjs", "public_planning.py", "joint.py")]
    research_inputs.extend((MODELS / "lineup-belief.json", MODELS / "value-v2.json"))
    locked = {"sources": sources, "selected_development_roots": sorted(selected), "source": digest(Path(__file__)),
              "parent": model_identity(args.parent), "terminal": model_identity(args.terminal),
              "search_inputs": {str(path): digest(path) for path in research_inputs},
              "draws": args.draws, "exact_followup_moves": SEARCH_TURNS, "local_planning_seconds": SEARCH_BUDGET,
              "opponent_continuation": "forecast-replies", "confidence": CONFIDENCE}
    save(args.output / "registration.json", locked)
    began = perf_counter()
    rows, counts = [], Counter()
    for cases, totals in parallel(collect, jobs, args.workers, cards, args):
        rows.extend(cases)
        counts.update(totals)
        print(dict(counts), flush=True)
    if (locked["parent"] != model_identity(args.parent) or locked["terminal"] != model_identity(args.terminal)
            or locked["source"] != digest(Path(__file__))
            or any(digest(path) != locked["search_inputs"][str(path)] for path in research_inputs)):
        raise RuntimeError("Continuation model or code changed")
    if counts["verified_games"] != len(jobs) or not rows or any(
            digest(Path(path) / file) != value for path, files in sources.items() for file, value in files.items()):
        raise RuntimeError("Archived games changed or incomplete continuation audit")
    save(args.output / "audit.json", {"counts": counts, "seconds": perf_counter() - began,
                                     "report": summarize(rows), "rows": rows})


if __name__ == "__main__":
    main()
