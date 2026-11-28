"""Test whether public opponent forecasts cover executed replies in development replays."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean
from time import perf_counter

from ..battle_league import configure_torch, load_model
from ..battle_value import SEARCH_REPLY
from ..draft_last_pick import mean_ci, other
from ..draft_leaf import CATALOG
from ..draft_league import parallel, read, save
from ..forecast import ForecastPolicy
from ..game import BATTLE, PREVIEW, ident
from ..joint import BattleHistory
from ..lab85 import BASE, MODELS, digests
from ..lineup import index_cards
from ..planning_bench import configure_worker
from ..reply_learning import LearnedReplies
from ..reply_lineup import ReplyLineup
from ..search import _key
from ..search85 import HypotheticalReplies, Search85
from ..sim import FORMAT, SEATS, Showdown
from ..tactics import load_card_profiles, tactical_actions
from .abra_opponent import AbraCourse, AbraEngine, fingerprints, mon_state, sheet
from .belief_matrix import solve, values
from .joint_reply_net import FullLegalReplies
from .reply_guard import CONFIRMED_GAIN, EXPERT_SECONDS, draw_seeds, exact_risk, missing_counter, own_probes
from .scout_matches import SearchScout
from .terminal_gate_audit import digest
from .terminal_panel import views
from .terminal_replay import development_games


MOVING_WINDOW = 5
FORECAST_MENU = 18
ARMS = ("current", "forecast-reserve", "local-net-reserve", "abra-reserve", "guard-reserve")
FULL_MENU_ARMS = ("full-legal-reserve", "full-legal-novel")
CONDITIONAL_ARM = "full-legal-conditional"


class ObservedProxy(HypotheticalReplies):
    def forecast(self, decision, seat, rosters, view, public_log, deadline):
        self.observed = decision
        self.view = view
        return super().forecast(decision, seat, rosters, view, public_log, deadline)


def public_history(roster, foe, events):
    history = BattleHistory(opponent_roster=roster)
    for event in events:
        fields = event.split("|")
        if len(fields) > 3 and fields[1] in {"switch", "drag"} and fields[2].startswith(foe):
            history.revealed.add(ident(fields[3].split(",", 1)[0]))
    return history


def forecast_top(decision, profiles, history):
    forecast = ForecastPolicy(profiles, SEARCH_REPLY)
    forecast.history = history
    ranked = tactical_actions(decision, card_profiles=profiles)[:FORECAST_MENU]
    return forecast.rank(decision, ranked)[0][0] if ranked else None


def reserve_reply(replies, candidate, width):
    shortlist = list(replies[:width])
    if candidate is not None and candidate not in shortlist:
        if len(shortlist) == width:
            shortlist[-1] = candidate
        else:
            shortlist.append(candidate)
    return shortlist


def conditional_reply(replies, probabilities, width, menu, ordinary, novelty):
    short = replies[:width]
    indices = {_key(action): i for i, action in enumerate(menu)}
    protected = {indices[_key(action)] for action in short}
    outside = [i for i in range(len(menu)) if i not in protected]
    if not outside:
        return None
    novelty_mass = novelty[outside].softmax(0)
    best = int(novelty_mass.argmax())
    if len(short) < width:
        return menu[outside[best]]
    existing = ordinary.softmax(0)
    candidate_mass = existing[outside].sum() * novelty_mass[best]
    last = short[-1]
    retained_mass = existing[indices[_key(last)]] + probabilities[len(short) - 1]
    # Both model heads contribute a single marginal probability. The existing
    # expert mixture and the new model have equal weight in this comparison.
    return menu[outside[best]] if candidate_mass > retained_mass else None


def abra_top(abra, opts, cards, planner, enemy, foe, rosters, evidence):
    bridge = AbraCourse(abra, opts.parser_source, opts.parser_runtime, cards, planner.profiles)
    game, turn, forced = bridge.observe_row(foe, {"own_proxy": planner.proxy.view,
                                                 "protocol_log": evidence["protocol_log"]})
    if forced:
        return None
    # The simulator's private request is for this hypothesized team of four.
    # Fill out the six public drafted cards without adding them to the bring set.
    known = {entry["species_id"] for entry in game["sheets"][foe]}
    for name in rosters[foe]:
        if name not in known:
            side = turn["state"]["sides"][foe]["mons"]
            side.append(mon_state(len(side), name, None))
            game["sheets"][foe].extend(sheet([name], bridge.catalog))
    result = abra.rank({"game": game, "turns": [turn]}, foe, enemy.actions, 1.)
    return enemy.actions[result["selected"]] if "selected" in result else None


def guard_label(planner, seat, world, ours, replies, candidate, evidence):
    screen = exact_risk(planner.worker, seat, world, ours, replies, candidate,
                        draw_seeds(seat, evidence["events"], "screen", 2), perf_counter() + .7)
    held = exact_risk(planner.worker, seat, world, ours, replies, candidate,
                      draw_seeds(seat, evidence["events"], "holdout", 3), perf_counter() + .7)
    if screen is None or held is None:
        return None
    return held | {"confirmed_on_other_draws": screen["max_added_risk"] >= CONFIRMED_GAIN}


def matrix_labels(planner, seat, world, ours, replies, weights, events):
    result = []
    for stream in ("matrix-a", "matrix-b"):
        answer = planner.worker.call("evaluate", seat=seat, world=world, ours=ours, replies=replies,
                                     seeds=draw_seeds(seat, events, stream, 3), planning=1,
                                     interaction=True, spread_hp=True, budget_ms=700)
        if "matrix" not in answer:
            return None
        result.append([[fmean(branch) for branch in action] for action in answer["matrix"]])
    return result, weights


def compare_matrices(worlds):
    import numpy as np

    complete = [world for world in worlds if world["matrix"] is not None]
    if not complete:
        return []
    total = sum(world["weight"] for world in complete)
    tables = [[(world["weight"] / total, np.asarray(world["matrix"][0][side]), np.asarray(world["matrix"][1]))
               for world in complete] for side in (0, 1)]
    effects = []
    for learn, held in (tables, tables[::-1]):
        scores = sum(weight * (.9 * (matrix @ prior) + .1 * matrix.min(axis=1)) for weight, matrix, prior in learn)
        anchor = int(scores.argmax())
        mixture, change = solve(learn, anchor)
        expected, security = values(mixture, held)
        base = np.zeros(len(scores))
        base[anchor] = 1.
        base_expected, base_security = values(base, held)
        effects.append({"active": change is not None, "expected": expected - base_expected,
                        "security": security - base_security})
    return effects


def assess(planner, decision, seat, evidence, scout, full_legal, abra, opts, cards, counts):
    turn, foe, events = decision.observation["turn"], other(seat), evidence["events"]
    planner._observe(turn, events, foe)
    planner.cursor = (turn, len(events))
    rosters = {seat: planner.our_roster, foe: planner.joint.history.opponent_roster}
    expected = {_key(a) for a in decision.actions}
    records = []
    screen_width = 4 if len(decision.actions) > 18 else 7
    for world, (team, weight) in enumerate(planner._deployments(foe, events)[:planner.worlds]):
        result = planner._world(decision, seat, foe, evidence, rosters, team, world, expected, perf_counter() + 2.)
        if result is None:
            continue
        (_, replies, probabilities), distributions = result
        planner.pending[team] = weight, distributions
        enemy = planner.proxy.observed
        history = public_history(rosters[seat], seat, events)
        start = perf_counter()
        proposed = forecast_top(enemy, planner.profiles, history)
        elapsed = perf_counter() - start
        additions = {"current": None, "forecast-reserve": proposed}
        conditional, full_elapsed, learned_risk = {}, None, None
        if scout:
            start = perf_counter()
            logits, _, net_menu = scout.infer(enemy, history)
            additions["local-net-reserve"] = net_menu[int(logits.argmax())]
            counts["local_net_ms"] += (perf_counter() - start) * 1000
            counts["local_net_calls"] += 1
        if full_legal:
            start = perf_counter()
            logits, novelty, menu = full_legal.infer(enemy, history)
            order = logits.argsort(descending=True).tolist()
            additions["full-legal-reserve"] = menu[order[0]]
            present = {_key(action) for action in replies}
            additions["full-legal-novel"] = next((menu[i] for i in order if _key(menu[i]) not in present), None)
            if novelty is not None:
                conditional = {width: conditional_reply(replies, probabilities, width, menu, logits, novelty)
                               for width in (screen_width, 7)}
                counts["conditional_primary_insertions"] += conditional[screen_width] is not None
                counts["conditional_refinement_insertions"] += conditional[7] is not None
            full_elapsed = (perf_counter() - start) * 1000
            counts["full_legal_ms"] += full_elapsed
            counts["full_legal_calls"] += 1
        if abra:
            start = perf_counter()
            try:
                proposal = abra_top(abra, opts, cards, planner, enemy, foe, rosters, evidence)
            except (KeyError, ValueError, RuntimeError, IndexError):
                proposal = None
            additions["abra-reserve"] = proposal
            counts["abra_ms"] += (perf_counter() - start) * 1000
            counts["abra_calls"] += 1
            counts["abra_mapped"] += proposal is not None
        guard = None
        if opts.model_risk and conditional.get(screen_width) is not None:
            learned_risk = guard_label(planner, seat, world, own_probes(decision, planner.profiles),
                                       replies[:screen_width], conditional[screen_width], evidence)
            counts["model_risk_screened"] += 1
            counts["model_risk_scored"] += learned_risk is not None
        if opts.guard:
            start = perf_counter()
            probes = own_probes(decision, planner.profiles)
            extra = missing_counter(enemy, planner.profiles, rosters[seat], probes, replies[:screen_width],
                                    start + EXPERT_SECONDS)
            additions["guard-reserve"] = None
            counts["guard_calls"] += 1
            counts["guard_ms"] += (perf_counter() - start) * 1000
            if extra is not None:
                counts["guard_proposed"] += 1
                guard = guard_label(planner, seat, world, probes, replies[:screen_width], extra, evidence)
                counts["guard_scored"] += guard is not None
                if guard and guard["confirmed_on_other_draws"]:
                    counts["guard_confirmed"] += 1
                    additions["guard-reserve"] = extra
        matrices = None
        if opts.matrix:
            probes = own_probes(decision, planner.profiles)
            matrices = matrix_labels(planner, seat, world, probes, replies, probabilities, events)
            counts["matrix_worlds"] += matrices is not None
        current = list(map(_key, replies))
        def shortlist(width):
            candidates = additions | ({CONDITIONAL_ARM: conditional[width]} if conditional else {})
            return {arm: list(map(_key, reserve_reply(replies, action, width))) for arm, action in candidates.items()}

        records.append({"world": world, "weight": weight, "legal": set(map(_key, enemy.actions)), "forecast_seconds": elapsed,
                        "experts": distributions, "full_legal_ms": full_elapsed,
                        "screens": shortlist(screen_width), "replies": shortlist(7),
                        "mass": dict(zip(current, probabilities, strict=True)), "guard": guard,
                        "model_risk": learned_risk, "matrix": matrices})
    return records


def observe_moves(rows, root, rival, turn, actual, worlds, arms):
    key = _key(actual)
    primary = worlds[0] if worlds else None
    legal = any(key in world["legal"] for world in worlds)
    assignments = {}
    for arm in arms:
        assignments[arm] = {
            "primary_screen_covered": bool(primary and key in primary["screens"][arm]),
            "refinement_covered": any(key in world["replies"][arm] for world in worlds),
        }
    rows.append({"root": root, "rival": rival, "turn": turn, "worlds": len(worlds), "target_legal": legal,
                 "executed_mass": sum(w["weight"] * w["mass"].get(key, 0.) for w in worlds),
                 "forecast_ms": [w["forecast_seconds"] * 1000 for w in worlds],
                 "full_legal_ms": [w["full_legal_ms"] for w in worlds if w["full_legal_ms"] is not None],
                 "experts_covered": sorted({expert for w in worlds for expert, dist in w["experts"].items() if key in dist}),
                 "guard": [w["guard"] for w in worlds if w["guard"] is not None],
                 "model_risk": [w["model_risk"] for w in worlds if w["model_risk"] is not None],
                 "matrix": compare_matrices(worlds),
                 "arms": assignments})


def run(games, cards, opts, arms):
    configure_torch()
    profiles = load_card_profiles(cards, with_sets=True)
    catalog, indexed = {card["card_id"]: card for card in cards}, index_cards(cards)
    rows, counts = [], Counter()
    with ExitStack() as stack:
        live = stack.enter_context(Showdown())
        simulated = stack.enter_context(Showdown(public_search=True))
        configure_worker(simulated, cards, MODELS / "value-v2.json")
        proxy = ObservedProxy(stack, opts.ace_trainer, indexed)
        learned = LearnedReplies(MODELS / "reply", profiles)
        lineup = ReplyLineup(MODELS / "lineup-belief.json", cards, profiles)
        scout = SearchScout(profiles, load_model(opts.reply_net, cards)) if opts.reply_net else None
        full_legal = FullLegalReplies(profiles, opts.full_legal_reply_net) if opts.full_legal_reply_net else None
        abra = stack.enter_context(AbraEngine(opts.abra_source)) if opts.abra_source else None
        for _, root, _, rival, game in games:
            seat = game["actor"]
            foe = other(seat)
            rosters = {who: [catalog[card] for card in game["roster"][who]] for who in SEATS}
            reply = live.call("start", format=FORMAT, seed=game["battle_seed"], rosters=rosters,
                              search_seats=[seat], proxy_seats=[seat])
            planner = Search85(profiles, simulated, proxy=proxy, learned=learned, lineup_model=lineup, **BASE)
            trace = iter(game["trace"])
            for _ in range(500):
                if reply["ended"]:
                    break
                pending = views(reply)
                actions = {}
                for who, (decision, _) in pending.items():
                    if decision.phase == PREVIEW:
                        actions[who] = decision.validate(game["lineups"][who])
                    else:
                        event = next(trace)
                        if decision.phase != BATTLE or (who, decision.observation["turn"]) != (event["seat"], event["turn"]):
                            raise ValueError("Recorded battle diverged before scoring opponent coverage")
                        actions[who] = decision.validate(event["action"])
                if seat in pending:
                    decision, view = pending[seat]
                    if decision.phase == PREVIEW:
                        planner.observe_preview(decision, actions[seat])
                    else:
                        turn = decision.observation["turn"]
                        evidence = view["search"]
                        planner.joint.observe(decision)
                        if evidence["force_switch"] and len(decision.actions) > 1:
                            counts["nontrivial_replacement"] += 1
                        if turn <= MOVING_WINDOW and foe in pending and not evidence["force_switch"] and len(decision.actions) > 1:
                            worlds = assess(planner, decision, seat, evidence, scout, full_legal, abra, opts, cards, counts)
                            observe_moves(rows, root, rival, turn, actions[foe], worlds, arms)
                        planner.joint.record(decision, actions[seat])
                for who, action in actions.items():
                    reply = live.call("choose", seat=who, action=action)
            if not reply["ended"] or reply["winner"] != game["winner"] or next(trace, None) is not None:
                raise ValueError("A source game did not replay through its recorded result")
            counts["games_replayed"] += 1
    return rows, counts


def report(rows, arms):
    rivals = sorted({row["rival"] for row in rows})
    result = {}
    for rival in (*rivals, "all"):
        sample = [row for row in rows if rival in (row["rival"], "all")]
        valid = [row for row in sample if row["target_legal"]]
        coverage = {}
        latency = sorted(x for row in valid for x in row["forecast_ms"])
        for metric in ("primary_screen_covered", "refinement_covered"):
            comparisons = {}
            for arm in arms:
                deltas = defaultdict(list)
                for row in valid:
                    deltas[row["root"]].append(int(row["arms"][arm][metric]) - int(row["arms"]["current"][metric]))
                pool_gains = [fmean(values) for values in deltas.values()]
                comparisons[arm] = {"covered": sum(row["arms"][arm][metric] for row in valid),
                                    "gain": fmean(pool_gains) if pool_gains else None, "paired_ci95": mean_ci(pool_gains)}
            coverage[metric] = comparisons
        result[rival] = {"positions": len(sample), "worlds_available": sum(row["worlds"] > 0 for row in sample),
                         "target_mapped_to_world": len(valid), "coverage": coverage,
                         "forecast_p95_ms": latency[int(.95 * (len(latency) - 1))] if latency else None}
        full_times = sorted(x for row in sample for x in row["full_legal_ms"])
        if full_times:
            result[rival]["full_legal_p95_ms"] = full_times[int(.95 * (len(full_times) - 1))]
        for field in ("guard", "model_risk"):
            predicted = [(row["root"], test) for row in sample for test in row[field]]
            for outcome, observations in (("validation", predicted), ("confirmation", [
                (root, test) for root, test in predicted if test["confirmed_on_other_draws"]
            ])):
                if not observations:
                    continue
                by_pool = defaultdict(list)
                for root, test in observations:
                    by_pool[root].append(test["max_added_risk"])
                clusters = [fmean(values) for values in by_pool.values()]
                hits = sum(test["max_added_risk"] > .1 for _, test in observations)
                table = {"scored_worlds": len(observations), "max_added_risk_mean_by_pool": fmean(clusters),
                         "paired_ci95": mean_ci(clusters)}
                if outcome == "validation":
                    table["strictly_worse_than_screen"] = sum(test["max_added_risk"] > 0 for _, test in observations)
                    table["worse_by_point_one"] = hits
                else:
                    table["worse_on_independent_draws"] = hits
                result[rival][f"{field}_{outcome}"] = table
        effects = [(row["root"], item) for row in sample for item in row["matrix"] if item["active"]]
        if effects:
            summary = {}
            for metric in ("expected", "security"):
                by_pool = defaultdict(list)
                for root, observation in effects:
                    by_pool[root].append(observation[metric])
                clusters = [fmean(values) for values in by_pool.values()]
                summary[metric] = {"gain": fmean(clusters), "paired_ci95": mean_ci(clusters)}
            result[rival]["matrix_cross_check"] = {"qualified_folds": len(effects), "pools": len(clusters), **summary}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("traces", "ace-trainer", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("reply-net", "full-legal-reply-net", "abra-source", "parser-source", "parser-runtime"):
        cli.add_argument(f"--{name}", type=Path)
    cli.add_argument("--guard", action="store_true")
    cli.add_argument("--model-risk", action="store_true")
    cli.add_argument("--matrix", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.output.exists() or args.workers < 1:
        cli.error("Require fresh output and at least one worker")
    if args.abra_source and not (args.parser_source and args.parser_runtime):
        cli.error("ABRA requires reviewed public parser fixtures")
    cards = read(CATALOG)
    games, manifests, trace_notes = development_games([args.traces], cards)
    arms = tuple(arm for arm, enabled in zip(ARMS, (True, True, args.reply_net, args.abra_source, args.guard),
                                            strict=True) if enabled)
    if args.full_legal_reply_net:
        arms += FULL_MENU_ARMS
        if read(args.full_legal_reply_net / "config.json")["network"].get("tail_head"):
            arms += (CONDITIONAL_ARM,)
    if args.model_risk and CONDITIONAL_ARM not in arms:
        cli.error("Risk screening needs a checkpoint with the conditional reply head")
    net = ({name: digest(args.reply_net / name) for name in ("config.json", "state_dict.pt")}
           if args.reply_net else None)
    full_net = ({name: digest(args.full_legal_reply_net / name) for name in ("config.json", "state_dict.pt")}
                if args.full_legal_reply_net else None)
    full_encoder = Path(__file__).with_name("joint_reply_net.py")
    fixed_abra = fingerprints(args.abra_source, args.parser_source, args.parser_runtime) if args.abra_source else None
    registration = {"trace_sources": manifests, "traces": trace_notes, "source_sha256": digest(Path(__file__)),
                    "inputs": digests(args.ace_trainer), "arms": arms, "turns": MOVING_WINDOW,
                    "local_net": net, "full_legal_net": full_net,
                    "full_legal_encoder_sha256": digest(full_encoder) if full_net else None, "abra": fixed_abra,
                    "hypothetical_model_history": "current board only", "model_risk": args.model_risk,
                    "reply_guard_sha256": digest(Path(__file__).with_name("reply_guard.py"))
                    if args.guard or args.model_risk else None,
                    "belief_matrix_sha256": digest(Path(__file__).with_name("belief_matrix.py")) if args.matrix else None,
                    "forecast_width": FORECAST_MENU, "stage": "public replay with plain battle posterior"}
    save(args.output / "registration.json", registration)
    beginning = perf_counter()
    rows, counts = [], Counter()
    for batch, subtotal in parallel(run, games, args.workers, cards, args, arms):
        rows.extend(batch)
        counts.update(subtotal)
    if digests(args.ace_trainer) != registration["inputs"]:
        raise RuntimeError("Registered response coverage sources changed")
    if net and any(digest(args.reply_net / name) != expected for name, expected in net.items()):
        raise RuntimeError("The local response checkpoint changed")
    if full_net and any(digest(args.full_legal_reply_net / name) != expected for name, expected in full_net.items()):
        raise RuntimeError("The full legal response checkpoint changed")
    if full_net and digest(full_encoder) != registration["full_legal_encoder_sha256"]:
        raise RuntimeError("The full legal reply encoder changed")
    if fixed_abra and fingerprints(args.abra_source, args.parser_source, args.parser_runtime) != fixed_abra:
        raise RuntimeError("The ABRA response checkpoint changed")
    result = {"report": report(rows, arms), "counts": dict(counts), "rows": rows, "seconds": perf_counter() - beginning}
    save(args.output / "coverage.json", result)
    print(result["report"], counts, flush=True)


if __name__ == "__main__":
    main()
