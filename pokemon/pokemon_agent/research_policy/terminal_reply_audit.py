"""Compare public one-turn reply risk with paired terminal outcomes."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random
from statistics import correlation
from time import perf_counter

import numpy as np

from ..battle_league import configure_torch
from ..battle_value import opponent
from ..draft_last_pick import other
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..game import BATTLE, PREVIEW
from ..joint import BattleHistory
from ..lab85 import BASE, MODELS, digests
from ..lineup import index_cards
from ..planning_bench import configure_worker
from ..reply_learning import LearnedReplies
from ..reply_lineup import ReplyLineup
from ..search import _key
from ..search85 import Search85
from ..sim import FORMAT, SEATS, Showdown
from ..tactics import load_card_profiles
from .reply_guard import CONFIRMED_GAIN, EXPERT_SECONDS, draw_seeds, missing_counter, own_probes
from .response_coverage import ObservedProxy
from .search_continuation_audit import search_evidence
from .terminal_gate_audit import digest, estimate
from .terminal_panel import public_log, remove_reset_marker, terminal, views, winning_value
from .terminal_replay import development_games


FOLLOWUPS = (("joint", "forecast-replies"), ("forecast-replies", "joint"))
WINDOWS = ((1, 2), (3, 5))


def terminal_matrix(engine, reply, profiles, actor, histories, ours, replies, seeds, counts):
    saved = engine.call("label_root")
    if saved != reply or set(views(saved)) != set(SEATS):
        raise ValueError("Both simultaneous requests must be unchanged and pending")
    foe = other(actor)
    values = np.empty((len(ours), len(replies), len(FOLLOWUPS), len(seeds)), dtype=np.float32)
    for i, our_action in enumerate(ours):
        for j, their_action in enumerate(replies):
            for style, (own, enemy) in enumerate(FOLLOWUPS):
                for k, seed in enumerate(seeds):
                    branch = engine.call("label_restore", seed=seed)
                    if remove_reset_marker(branch) != saved:
                        raise RuntimeError("A continuation altered its pending inputs")
                    actions = {actor: our_action, foe: their_action}
                    policies = {actor: opponent(profiles, own), foe: opponent(profiles, enemy)}
                    for player, (decision, _) in views(branch).items():
                        policy = policies[player]
                        policy.history = BattleHistory.from_snapshot(histories[player])
                        policy.observe(decision)
                        policy.record(decision, actions[player])
                        branch = engine.call("choose", seat=player, action=decision.validate(actions[player]))
                    values[i, j, style, k] = winning_value(terminal(engine, branch, policies, None), actor)
                    counts["terminal_games"] += 1
    if engine.call("label_restore") != saved:
        raise RuntimeError("The recorded trajectory failed to restore")
    return values


def public_matrix(worker, seat, world, ours, replies, evidence):
    results = []
    for stream in ("terminal-risk-a", "terminal-risk-b"):
        response = worker.call("evaluate", seat=seat, world=world, ours=ours, replies=replies,
                               seeds=draw_seeds(seat, evidence["events"], stream, 3), planning=1,
                               interaction=True, spread_hp=True, budget_ms=900)
        if "matrix" not in response:
            return None
        results.append(response["matrix"])
    return np.asarray(results, dtype=np.float32)


def select_threat(matrix):
    scores = matrix.mean(axis=2)
    reference = scores[:, :-1].argmin(axis=1)
    probe = int(np.argmax(scores[np.arange(len(reference)), reference] - scores[:, -1]))
    slot = int(reference[probe])
    return probe, slot, float(scores[probe, slot] - scores[probe, -1])


def potential_row(worker, planner, actor, pending, counts):
    decision, view = pending[actor]
    foe = other(actor)
    evidence = search_evidence(view) | {"protocol_log": public_log(view["pivot"]["protocol_log"])}
    if evidence["force_switch"] or len(decision.actions) < 3:
        return None
    expected = {_key(a) for a in decision.actions}
    rosters = {actor: planner.our_roster, foe: planner.joint.history.opponent_roster}
    ours = own_probes(decision, planner.profiles)
    turn, events = decision.observation["turn"], evidence["events"]
    planner._observe(turn, events, foe)
    planner.cursor = turn, len(events)
    counts["tested_positions"] += 1
    for number, (team, weight) in enumerate(planner._deployments(foe, events)[:planner.worlds]):
        setup = planner._world(decision, actor, foe, evidence, rosters, team, number, expected, perf_counter() + 1.5)
        if setup is None:
            continue
        (_, replies, masses), distributions = setup
        planner.pending[team] = weight, distributions
        width = 4 if len(decision.actions) > 18 else 7
        reference = replies[:width]
        if len(reference) < 2:
            continue
        candidate = missing_counter(planner.proxy.observed, planner.profiles, rosters[actor], ours,
                                    replies[:width], perf_counter() + EXPERT_SECONDS)
        if candidate is None:
            continue
        counts["public_nominations"] += 1
        candidates = [*reference, candidate]
        exact = public_matrix(worker, actor, number, ours, candidates, evidence)
        if exact is not None:
            probe, reference_slot, risk = select_threat(exact[0])
            # The public selection is fixed before the archived environment's
            # opponent menu is opened for offline legal-label matching only.
            theirs = {_key(action): action for action in pending[foe][0].actions}
            keys = [_key(candidates[reference_slot]), _key(candidate)]
            if any(key not in theirs for key in keys):
                counts["not_mappable"] += 1
                return None
            return {"ours": ours, "replies": candidates, "reply_mass": masses[:width],
                    "estimated_world_weight": weight, "world": number, "public_matrix": exact,
                    "selected": {"probe": probe, "reference": reference_slot, "first_split_risk": risk},
                    "original_replies": [theirs[key] for key in keys]}
        counts["public_timeout"] += 1
    return None


def replay(engine, worker, proxy, learned, lineup, profiles, card_index, job, draws, counts):
    _, root, pool, rival, game = job
    actor, trace = game["actor"], iter(game["trace"])
    histories = {seat: BattleHistory() for seat in SEATS}
    rosters = {seat: [card_index[name] for name in ids] for seat, ids in game["roster"].items()}
    planner = Search85(profiles, worker, proxy=proxy, learned=learned, lineup_model=lineup, **BASE)
    rng = Random(f"terminal-reply-v1/{pool}/{rival}/{actor}")
    reply = engine.call("start", format=FORMAT, rosters=rosters, seed=game["battle_seed"], pivot_seat=actor)
    rows, completed = [], set()
    for _ in range(500):
        if reply["ended"]:
            break
        pending = views(reply)
        actions = {}
        for seat, (decision, _) in pending.items():
            histories[seat].observe(decision)
            if decision.phase == PREVIEW:
                action = decision.validate(game["lineups"][seat])
                if seat == actor:
                    planner.observe_preview(decision, action)
            else:
                event = next(trace, None)
                if decision.phase != BATTLE or not event or (event["seat"], event["turn"]) != (seat, decision.observation["turn"]):
                    raise RuntimeError(f"Original trajectory drifted at {root}/{actor}/{rival}")
                action = decision.validate(event["action"])
            actions[seat] = action
        if actor in pending and pending[actor][0].phase == BATTLE:
            decision = pending[actor][0]
            planner.joint.observe(decision)
            turn = decision.observation["turn"]
            for window, (low, high) in enumerate(WINDOWS):
                if window in completed or not low <= turn <= high or other(actor) not in pending:
                    continue
                tested = potential_row(worker, planner, actor, pending, counts)
                if tested is None:
                    continue
                seeds = [tuple(rng.randrange(65536) for _ in range(4)) for _ in range(draws)]
                if len(set(seeds)) != draws or tuple(game["battle_seed"]) in seeds:
                    raise ValueError("Terminal draws must be fresh and paired")
                original = tested.pop("original_replies")
                saved = {seat: history.snapshot() for seat, history in histories.items()}
                ours = [tested["ours"][tested["selected"]["probe"]]]
                outcomes = terminal_matrix(engine, reply, profiles, actor, saved, ours, original, seeds, counts)
                tested["public_matrix"] = tested["public_matrix"].tolist()
                rows.append(tested | {"root": int(root), "rival": rival, "actor": actor, "turn": turn,
                                      "window": window, "terminal_matrix": outcomes.tolist()})
                completed.add(window)
            planner.joint.record(decision, actions[actor])
        for seat, action in actions.items():
            decision = pending[seat][0]
            if decision.phase == BATTLE:
                histories[seat].record(decision, action)
            reply = engine.call("choose", seat=seat, action=action)
    if not reply["ended"] or reply["winner"] != game["winner"] or next(trace, None) is not None:
        raise ValueError(f"Original winner did not replay at {root}/{actor}/{rival}")
    counts["verified_games"] += 1
    return rows


def collect(jobs, cards, args):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    catalog = {card["card_id"]: card for card in cards}
    indexed = index_cards(cards)
    lineups = ReplyLineup(MODELS / "lineup-belief.json", cards, profiles)
    learned = LearnedReplies(MODELS / "reply", profiles)
    counts, rows = Counter(), []
    with ExitStack() as stack:
        engine = stack.enter_context(Showdown(counterfactual_labels=True))
        worker = stack.enter_context(Showdown(public_search=True))
        configure_worker(worker, cards, MODELS / "value-v2.json")
        proxy = ObservedProxy(stack, args.ace_trainer, indexed)
        for job in jobs:
            rows.extend(replay(engine, worker, proxy, learned, lineups, profiles, catalog, job, args.draws, counts))
    return rows, counts


def summarize(rows):
    public_risk, terminal_risk, roots, admitted, outcomes = [], [], [], [], []
    for row in rows:
        public = np.asarray(row["public_matrix"])
        terminal = np.asarray(row["terminal_matrix"])
        selected = row["selected"]
        probe, ref, risk = selected["probe"], selected["reference"], selected["first_split_risk"]
        public_risk.append(float((public[1, probe, ref] - public[1, probe, -1]).mean()))
        difference = terminal[0, 0] - terminal[0, 1]
        terminal_risk.append(float(difference.mean()))
        outcomes.append(difference)
        admitted.append(bool(risk >= CONFIRMED_GAIN))
        roots.append(row["root"])
    outcomes = np.asarray(outcomes)
    anchor, short = np.asarray(admitted), np.asarray(public_risk)
    long = np.asarray(terminal_risk)
    observed = np.asarray(roots)
    return {"positions": len(rows), "public_first_split_admitted": int(anchor.sum()),
            "public_confirmed": int((anchor & (short >= CONFIRMED_GAIN)).sum()),
            "confirmed_positive_terminal": int((anchor & (short >= CONFIRMED_GAIN) & (long > 0)).sum()),
            "confirmed_negative_terminal": int((anchor & (short >= CONFIRMED_GAIN) & (long < 0)).sum()),
            "overall_short_long_correlation": correlation(public_risk, terminal_risk)
                if len(rows) >= 3 and short.std() > 0 and long.std() > 0 else None,
            "admitted_terminal_risk": {"overall": estimate(observed, outcomes.reshape(len(rows), -1) * anchor[:, None], anchor),
                **{f"{our}-{foe}": estimate(observed, outcomes[:, i] * anchor[:, None], anchor)
                   for i, (our, foe) in enumerate(FOLLOWUPS)}}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--ace-trainer", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--draws", type=int, default=5)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    if args.output.exists() or min(args.workers, args.draws) < 2:
        cli.error("Use fresh output with at least two draws and workers")
    cards = read(CATALOG)
    games, sources, note = development_games([args.source], cards)
    games = games[:args.limit]
    inputs = {str(path): digest(path) for path in (Path(__file__), Path(__file__).with_name("response_coverage.py"),
              Path(__file__).with_name("search_continuation_audit.py"), Path(__file__).with_name("reply_guard.py"))}
    lock = {"sources": sources, "source_notes": note, "inputs": inputs, "simulator": digests(args.ace_trainer),
            "draws": args.draws, "followups": FOLLOWUPS, "label_cap_per_match": len(WINDOWS), "games": len(games),
            "validation": "select pair on public one-turn seeds, score on separate public and terminal draws"}
    save(args.output / "registration.json", lock)
    start = perf_counter()
    rows, counts = [], Counter()
    for part, (batch, subtotal) in enumerate(parallel(collect, games, args.workers, cards, args)):
        save(args.output / "batches" / f"{part:02d}.json", {"counts": dict(subtotal), "rows": batch})
        rows.extend(batch)
        counts.update(subtotal)
        print(dict(counts), flush=True)
    if counts["verified_games"] != len(games) or not rows or digests(args.ace_trainer) != lock["simulator"] or any(
        digest(Path(path)) != expected for path, expected in inputs.items()
    ) or any(digest(Path(path) / file) != value for path, files in sources.items() for file, value in files.items()):
        raise RuntimeError("A source changed or the terminal reply audit is incomplete")
    save(args.output / "audit.json", {"report": summarize(rows), "counts": dict(counts), "rows": rows,
                                     "seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
