"""Ablate structured opponent intent and tactical proposals within one move clock."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .. import lab85
from ..game import BATTLE
from ..joint import PROTECT
from ..public_planning import _ordered
from ..research_ai85 import providers, study
from ..tactics import SLOTS, SPEED_CONTROL


BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot
ROLES = {
    "pressure": "Direct damage or a knockout that takes a resource immediately",
    "protect": "Protect or equivalent defensive shield to avoid this turn's targeting",
    "pivot": "Switching or a pivot move to preserve an attacker or take a better position",
    "speed": "Tailwind, Trick Room, Icy Wind or other immediate speed control",
    "disrupt": "Redirection, Fake Out, sleep, Encore or Taunt to interrupt a particular play",
}
DISRUPT = {"spore", "yawn", "followme", "ragepowder", "encore", "taunt", "fakeout", "thunderwave"}
PIVOT = {"partingshot", "uturn", "voltswitch", "flipturn"}


def roles(action):
    tags = set()
    for slot in SLOTS:
        atom = action[slot]
        move = atom.get("move_id")
        if atom["type"] == "switch" or move in PIVOT:
            tags.add("pivot")
        elif move in PROTECT:
            tags.add("protect")
        elif move in SPEED_CONTROL:
            tags.add("speed")
        elif move in DISRUPT:
            tags.add("disrupt")
        elif atom["type"] == "move":
            tags.add("pressure")
    return tags or {"pressure"}


def adjust(world, prediction):
    world_id, replies, original = world
    expected = [sum(prediction[tag] for tag in roles(action))/len(roles(action)) for action in replies]
    average = sum(p*w for p, w in zip(expected, original, strict=True))
    revised = [max(.65,min(1.55, 1. + 2.0*(p-average)))*w for p, w in zip(expected, original, strict=True)]
    total = sum(revised)
    return world_id, replies, [w/total for w in revised]


def advise_intent(service, decision, timeout):
    state = {"turn": decision.observation["turn"], "board": decision.observation}
    question = providers.choice(
        "Which one tactical intention is the opponent most likely to prioritize on this turn? "
        "Use the HP, types, public field effects and exposed Pokémon. Do not assume unseen reserves.",
        ROLES,
    )
    answers = providers.select_jev(service, BATTLE, state, {"intent": question}, timeout)
    likelihood = providers.probabilities(answers.get("intent"), ROLES)
    if likelihood is not None:
        service.records[-1]["accepted"] = True
        service.records[-1]["worlds_reweighted"] = 0
        return dict(zip(ROLES, likelihood, strict=True))
    return None


def suggest(service, decision, ranked, coarse, timeout):
    baseline = ranked[0]
    represented = roles(baseline)
    options = []
    for tag in ("protect", "pivot", "speed", "disrupt"):
        if tag in represented:
            continue
        choices = [action for action in coarse if action not in options and action != baseline and tag in roles(action)]
        if choices:
            options.append(choices[0])
    if len(options) < 2:
        return None
    menu = {str(i): action for i, action in enumerate(options)}
    answer = providers.select_deepseek(service, BATTLE,
        {"board": decision.observation, "moves":decision.move_info, "reference":baseline, "options":menu},
        "Nominate one alternative with the best two-turn plan to take or preserve tempo. Think about the safest "
        "switch, a Protect to maintain an incoming position, redirection, or a speed-control swing. The reference "
        'remains available. A separate rules search will check the alternative. Return {"id":"0"}.', timeout)
    valid = isinstance(answer.get("id"),str) and answer["id"] in menu
    service.records[-1].update(accepted=valid,changed=False)
    return decision.validate(menu[answer["id"]]) if valid else None


def attach(battle, jev, flash):
    original, worlds, proposals = battle._plan, battle._world, battle._proposals
    intent, alternate = None, None

    def play_world(*args, **kwargs):
        result = worlds(*args, **kwargs)
        if intent is None or result is None:
            return result
        world, distributions = result
        reweighted = adjust(world, intent)
        if reweighted[2] != world[2]:
            jev.records[-1]["worlds_reweighted"] += 1
        return reweighted, distributions

    def offer(*args, **kwargs):
        candidates = proposals(*args, **kwargs)
        return _ordered([alternate], candidates)[:max(1,len(candidates))] if alternate is not None else candidates

    def plan(decision, seat, evidence, ranked, coarse):
        nonlocal intent, alternate
        started = perf_counter()
        intent = alternate = None
        original_budget = battle.move_budget
        board = decision.observation
        if 2 <= board["turn"] <= 4 and all(board["active"]) and all(board["opponents"]) and len(decision.actions) >= 12:
            if jev is not None and jev.available:
                intent = advise_intent(jev, decision, .95)
            available = original_budget - (perf_counter()-started)
            if flash is not None and flash.available and available > 2.4:
                alternate = suggest(flash, decision, ranked, coarse, min(1.45,available-2.0))
        elapsed = perf_counter()-started
        if intent is not None or alternate is not None:
            battle.move_budget = max(.35, original_budget-elapsed)
        elif elapsed > .05:
            battle.move_budget = max(.35, original_budget-elapsed)
        try:
            selected = original(decision, seat, evidence, ranked, coarse)
        finally:
            battle.move_budget = original_budget
        if alternate is not None:
            flash.records[-1]["changed"] = selected == alternate
        return selected

    return patch.multiple(battle, _plan=plan, _world=play_world, _proposals=offer)


def evaluate(root, cards, rival, args, arm, spec):
    if arm == "frozen":
        return BASE_EVALUATE(root, cards, rival, args, arm, spec)
    if arm not in ("jev", "deepseek", "combined"):
        raise ValueError("Use only frozen, jev, deepseek and combined")
    from os import getenv

    play = lab85.play

    def observed(experiment, catalog, seed, seat, rival, opponent, indexed, candidate):
        jev = providers.Service(providers.JEV, getenv("TYPESAFE_API_KEY"), limit=1) if arm != "deepseek" else None
        flash = providers.Service(args.deepseek, getenv("DEEPSEEK_API_KEY"), limit=1) if arm != "jev" else None
        try:
            with attach(candidate.battle, jev, flash):
                result = play(experiment, catalog, seed, seat, rival, opponent, indexed, candidate)
            result["tactical_advice_api"] = [e for service in (jev,flash) if service for e in service.records]
            return result
        finally:
            for service in (jev,flash):
                if service:
                    service.close()

    with patch.object(lab85,"play",observed):
        return BASE_EVALUATE(root, cards, rival, args, "frozen", spec)


def snapshot(*params):
    return BASE_SNAPSHOT(*params) | {"tactical_advice_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                                    "match_budget":"provider time debited from existing public search budget"}


if __name__ == "__main__":
    with patch.object(study, "evaluate_arm", evaluate), patch.object(study, "snapshot", snapshot):
        study.main()
