"""Matched full-game ablations of lineup learning and bounded remote advice."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
from multiprocessing import get_context
from os import environ, getenv
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .. import blind85, lab85, quicksilver80
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, PREVIEW
from ..planning_bench import paired_gain
from ..research_learn80 import draft_matches, matches, preview_matches, preview_outcome, preview_qualify
from ..strength import summarize
from .. import guards
from . import providers
from .providers import FLASH, JEV, KEY_NAMES, PRO, Service, choice, credentials, probabilities, select_deepseek, select_jev


ARMS = {
    "frozen": (False, False, False),
    "lineup": (True, False, False),
    "jev": (False, True, False),
    "deepseek": (False, False, True),
    "combined": (True, True, True),
}
DEFAULT_ARMS = tuple(ARMS)
ARMS.update({"lineup-jev": (True, True, False), "lineup-deepseek": (True, False, True),
             "frozen-jev-deepseek": (False, True, True)})


def observe_opposition(service, prior, counts):
    original = prior.scenarios

    def scenarios(reverse, predicted, replies):
        actions, weights = original(reverse, predicted, replies)
        if len(actions) < 2:
            return actions, weights
        options = {f"P{i}": action for i, action in enumerate(actions)}
        state = {"phase": PREVIEW, "predicted_player": reverse.observation}
        question = choice("Which four and ordered lead pair is the player in this public roster matchup most "
                          "likely to select? Consider speed control, opposing lead threats and defensive pivots.", options)
        answers = select_jev(service, PREVIEW, state, {"opponent_lineup": question}, 2.5)
        answer = answers.get("opponent_lineup")
        likelihood = probabilities(answer, options)
        if likelihood is None:
            return actions, weights
        mixed = [0.65 * old + 0.35 * new for old, new in zip(weights, likelihood, strict=True)]
        order = sorted(range(len(actions)), key=mixed.__getitem__, reverse=True)
        service.records[-1].update(accepted=True, reordered=order != list(range(len(actions))),
                                   l1=round(sum(abs(a - b) for a, b in zip(weights, mixed, strict=True)), 5))
        counts["jev_forecast_applied"] += 1
        counts["jev_forecast_reordered"] += order != list(range(len(actions)))
        return [actions[index] for index in order], [mixed[index] for index in order]

    return patch.object(prior, "scenarios", scenarios)


def review_battle(service, planner, *, last_turn=5):
    original_plan, original_score = planner._plan, planner._score
    review = []
    tracker = guards.FieldTracker()

    def score(world, seat, actions, seeds, deadline, depth):
        values = original_score(world, seat, actions, seeds, deadline, depth)
        if values is not None and depth == 2:
            review.append((actions, values))
        return values

    def advise(decision, selected, started):
        if (not service.available or (last_turn is not None and decision.observation["turn"] > last_turn)
                or not all(decision.observation["active"])):
            return selected
        left = min(t for t in (decision.seconds_left or 50., decision.bank_seconds_left or 420.))
        timeout = min(6.5, left - (perf_counter() - started) - 3., guards.TURN_TOTAL - (perf_counter() - started))
        menu, scores = matches.advice_menu(selected, review)
        if timeout < 2.0 or not scores:
            return selected
        # The LLM may not switch to an option that wastes type effectiveness; the search's own pick stays allowed.
        viable = [(action, score) for action, score in zip(menu, scores, strict=True)
                  if score["mean_relative_to_default"] >= -.10 and score["worst_relative_to_default"] >= -.30
                  and not guards.hard_issues(action, decision, tracker)
                  and (action == selected or not guards.downgrades(action, decision))]
        situational = {}
        for action, score, reason in guards.situational_options(review, selected, decision, tracker):
            if all(action != existing for existing, _ in viable):
                viable.append((action, score))
            situational[guards._key(action)] = reason
        planner.counts["situational_offered"] += bool(situational)
        if len(viable) < 2:
            return selected
        labels = {str(i): (action, score | {"warnings": guards.warnings(action, decision, tracker),
                                            "notes": guards.option_notes(action, decision),
                                            "situational": situational.get(guards._key(action))})
                  for i, (action, score) in enumerate(viable)}
        state = {"observation": decision.observation, "moves": decision.move_info,
                 "own_turns_on_field": tracker.turns_on_field(decision),
                 "rules": guards.RULES_FOR_LLM,
                 "actions_and_rollout_margins": labels}
        instruction = (
            "Choose among near-tied Showdown finalists. Prefer action 0 unless you see a concrete future-turn "
            "advantage: a safer reserve switch, maintaining speed control through the endgame, protecting a win "
            "condition, or punishing a likely Protect. Larger rollout margins are better. Respect the listed rules "
            "and avoid options whose warnings apply. Options marked situational were added because they knock out "
            "a low-HP foe (finish), switch out a physical attacker whose Attack was dropped (reset), or set Tailwind "
            "or Trick Room when that flips who moves first (speed); their notes state the concrete effect. Choose one "
            "when that effect is worth its slightly lower rollout margin, for example a foe left at low HP would "
            "otherwise act again, or speed control lets our attackers move first for the next turns. Notes also give each attack's type "
            "effectiveness; do not switch to an option whose attack is resisted or has a much better-typed "
            "alternative unless you name the concrete reason. The next-turn plan must "
            'be possible given speed, HP and known remaining Pokémon. Return {"id":"0","plan":"one short reason"}.'
        )
        answer = select_deepseek(service, BATTLE, state, instruction, timeout)
        valid = isinstance(answer.get("id"), str) and answer["id"] in labels
        recommended = decision.validate(labels[answer["id"]][0]) if valid else selected
        service.records[-1].update(accepted=valid, changed=recommended != selected)
        planner.counts["deepseek_chosen_change"] += recommended != selected
        planner.counts["situational_chosen"] += valid and recommended != selected and guards._key(recommended) in situational
        return recommended

    def plan(decision, seat, evidence, ranked, coarse):
        started = perf_counter()
        review.clear()
        # Add only our own extra seconds and remove exactly those afterwards, so budget changes
        # the planner makes by itself (e.g. +2.1 s when its reply model activates) are kept.
        extra = guards.search_budget(decision, planner.move_budget) - planner.move_budget
        more_worlds = guards.search_worlds(decision, planner.worlds) - planner.worlds
        planner.counts["budget_extended"] += extra > 0 or more_worlds > 0
        planner.move_budget += extra
        planner.worlds += more_worlds
        try:
            selected = original_plan(decision, seat, evidence, ranked, coarse)
        finally:
            planner.move_budget -= extra
            planner.worlds -= more_worlds
        tracker.update(decision)
        selected, reason = guards.repair(selected, decision, tracker, review)
        if reason:
            planner.counts["guard_replaced"] += 1
        forced = guards.forced_speed(selected, decision, tracker) if guards.speed_mode() == "force" else None
        if forced is not None:
            planner.counts["speed_forced"] += 1
            final = forced  # the rollouts look one turn ahead and undervalue speed control; do not let review undo it
        else:
            final = advise(decision, selected, started)
        tracker.record(final, decision)
        return final

    return patch.object(planner, "_score", score), patch.object(planner, "_plan", plan)


def evaluate_arm(root, cards, rival, args, arm, spec):
    larger, jev, deepseek = ARMS[arm]
    original_play = lab85.play

    def play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate):
        with ExitStack() as stack:
            services = {}
            for model, enabled, env in ((JEV, jev, "TYPESAFE_API_KEY"),
                                        (args.deepseek, deepseek, "DEEPSEEK_API_KEY")):
                if enabled:
                    limit = getattr(args, "battle_api_limit", 1) if model != JEV else 1
                    service = Service(model, getenv(env), limit=limit)
                    services[model] = service
                    stack.callback(service.close)
            if jev:
                stack.enter_context(observe_opposition(services[JEV], candidate.preview.lead_prior, candidate.preview.counts))
            if deepseek:
                for adapter in review_battle(services[args.deepseek], candidate.battle,
                                             last_turn=getattr(args, "last_api_turn", 5)):
                    stack.enter_context(adapter)
            result = original_play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate)
            result["candidate_api"] = [record for service in services.values() for record in service.records]
            return result

    settings = (args.ace_trainer, spec["variant"], spec["preview"], None, None, spec["draft_review"],
                spec["full_preview"], Path(spec["lead_model"]), Path(spec["action_model"]),
                spec["deep_preview"], args.quicksilver, spec["research80"])
    with patch.object(lab85, "play", play):
        games, cpu = draft_matches.evaluate([root], cards, [rival], *settings,
                                            checkpoint=args.lineup if larger else args.teacher,
                                            battle_checkpoint=None)
    return games[root][rival], cpu


def snapshot(args, cards, spec):
    rivals = list(args.opponents)
    base = quicksilver80.freeze(args.ace_trainer, args.quicksilver, spec, args.pairs, False,
                                rivals, args.workers, cards)
    files = [Path(__file__), Path(providers.__file__), Path(draft_matches.__file__), Path(preview_matches.__file__),
             Path(preview_qualify.__file__), Path(preview_outcome.__file__)]
    for checkpoint in (args.teacher, args.lineup):
        files.extend(checkpoint / name for name in ("config.json", "state_dict.pt"))
    return base | {"arms": args.arms, "deepseek_model": args.deepseek,
                   "experiment_files": {str(path): sha256(path.read_bytes()).hexdigest() for path in files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ace-trainer", type=Path, required=True)
    parser.add_argument("--quicksilver", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path("checkpoints/research-learn80/preview-outcome-v1"))
    parser.add_argument("--lineup", type=Path, required=True)
    parser.add_argument("--opponents", nargs="+", choices=(lab85.QUICKSILVER, *quicksilver80.GENERALIZATION), required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(DEFAULT_ARMS))
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--deepseek", choices=(FLASH, PRO), default=FLASH)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    max_calls = 2 * args.pairs * len(args.opponents) * sum(sum(ARMS[arm][1:]) for arm in args.arms)
    max_calls += 16 * args.pairs * len(args.arms) * (lab85.QUICKSILVER_JEV in args.opponents)
    if (args.output.exists() or not 1 <= args.pairs or not 1 <= args.workers or max_calls > 300
            or len(args.arms) != len(set(args.arms)) or len(args.opponents) != len(set(args.opponents))):
        parser.error("Use fresh output, distinct arms and opponents, and at most 300 API attempts")
    required = []
    if any(ARMS[arm][1] for arm in args.arms) or lab85.QUICKSILVER_JEV in args.opponents:
        required.append(KEY_NAMES[JEV])
    if any(ARMS[arm][2] for arm in args.arms):
        required.append(KEY_NAMES[args.deepseek])
    try:
        configure_credentials(required, args.env_file)
    except ValueError as error:
        parser.error(str(error))
    cards = read(CATALOG)
    spec = read(Path("checkpoints/research80/draft-bundles-candidate.json"))
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    prior = blind85.used_pools(cards)
    for root in args.prior_workspace:
        prior.update(blind85.used_pools(cards, root))
    if not prior.isdisjoint(pools.values()):
        raise ValueError("A development pool has already appeared")
    locked = snapshot(args, cards, spec)
    save(args.output / "registration.json", {"pools": pools, "frozen": locked, "max_api_attempts": max_calls})
    records = {arm: {root: {} for root in roots} for arm in args.arms}
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        pending = {executor.submit(evaluate_arm, root, cards, rival, args, arm, spec): (root, rival, arm)
                   for root in roots for rival in args.opponents for arm in args.arms}
        for task in as_completed(pending):
            root, rival, arm = pending[task]
            games, cpu = task.result()
            if len(games) != 2 or {game["actor"] for game in games} != {"p1", "p2"}:
                raise ValueError("Missing opposite seats")
            records[arm][root][rival] = games
            save(args.output / "batches" / f"{root}-{rival}-{arm}.json",
                 {"games": games, "python_cpu": cpu})
            print(arm, rival, root, sum(game["actor"] == game["winner"] for game in games), "/ 2", flush=True)
    if snapshot(args, cards, spec) != locked:
        raise RuntimeError("Inputs changed during the study")
    report = {arm: {rival: summarize([row[rival] for row in rows.values()]) for rival in args.opponents}
              for arm, rows in records.items()}
    control = {str(root): row for root, row in records.get("frozen", {}).items()}
    for arm, rivals in report.items():
        quicksilver80.print_report(rivals)
        if control and arm != "frozen":
            for rival in rivals:
                rivals[rival]["gain"] = paired_gain(records[arm], control, rival)
    save(args.output / "matches.json", {"pools": pools, "report": report, "records": records,
                                      "wall_seconds": perf_counter() - started})


def configure_credentials(names, env_file=None):
    keys, sources = credentials(names, env_file)
    missing = [name for name in names if name not in keys]
    if missing:
        raise ValueError(f"Missing {', '.join(missing)}. Use the process environment or --env-file.")
    environ.update(keys)
    for name in names:
        print(f"{name} configured via {sources[name]}", flush=True)


def credential(name):
    configure_credentials([name])


if __name__ == "__main__":
    main()
