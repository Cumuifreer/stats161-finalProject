"""Test a durable DeepSeek plan formed at Preview and checked against Battle search."""

from hashlib import sha256
from os import getenv
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .. import lab85
from ..game import PREVIEW, ident
from ..joint import PROTECT
from ..research_ai85 import providers, study
from ..research_learn80.matches import advice_menu
from ..tactics import SLOTS, SPEED_CONTROL


BASE_EVALUATE, BASE_SNAPSHOT = study.evaluate_arm, study.snapshot
GOALS = {"preserve", "speed", "disrupt", "neutral"}
DISRUPT = {"spore", "encore", "taunt", "followme", "ragepowder", "fakeout"}


class StrategicPreview:
    def __init__(self, policy, service):
        self.policy = policy
        self.service = service
        self.goal = "neutral"
        self.resource = None

    def __getattr__(self, key):
        return getattr(self.policy, key)

    def __call__(self, decision):
        started = perf_counter()
        selected = self.policy(decision)
        left = (decision.seconds_left or 85.) - (perf_counter()-started)
        if left < 9.:
            return selected
        result = providers.select_deepseek(self.service, PREVIEW,
            {"selected_lineup": selected, "public_rosters": decision.observation,
             "public_opponent_hypotheses": self.policy.opposition_forecast[:4]},
            "State one durable objective for the next several turns given the chosen four Pokémon. "
            "Use preserve for a key Pokémon that should be kept safe for the endgame, speed for establishing "
            "speed control when needed, disrupt for disabling an important enemy role, or neutral if none is "
            'clearly favorable. Return {"goal":"preserve","resource":"exact species from our lineup"}.',
            min(5., left-4.))
        goal = result.get("goal")
        named = result.get("resource")
        resource = ident(named) if isinstance(named,str) else None
        valid = isinstance(goal,str) and goal in GOALS and (goal != "preserve" or resource in selected["bring"])
        self.service.records[-1].update(accepted=valid, action_changes=0, eligible_reviews=0)
        if valid:
            self.goal, self.resource = goal, resource
            self.service.records[-1]["goal"] = goal
        return selected

    def supports(self, decision, action):
        active = decision.observation["active"]
        if self.goal == "preserve":
            return any(mon and mon["species"] == self.resource and mon.get("hp",1.) < .70
                       and (action[slot]["type"] == "switch" or action[slot].get("move_id") in PROTECT)
                       for slot,mon in zip(SLOTS,active,strict=True))
        if self.goal == "speed":
            if "tailwind" in decision.observation["side_conditions"]:
                return False
            return any(action[slot].get("move_id") in SPEED_CONTROL for slot in SLOTS)
        if self.goal == "disrupt":
            return any(action[slot].get("move_id") in DISRUPT for slot in SLOTS)
        return False


def enact(battle, plan):
    original, score = battle._plan, battle._score
    review = []

    def see(world, seat, actions, seeds, deadline, depth):
        values = score(world, seat, actions, seeds, deadline, depth)
        if values is not None and depth == 2:
            review.append((actions,values))
        return values

    def choose(decision, seat, evidence, ranked, coarse):
        review.clear()
        selected = original(decision,seat,evidence,ranked,coarse)
        if plan.goal == "neutral" or plan.supports(decision,selected) or decision.observation["turn"] > 8:
            return selected
        menu, notes = advice_menu(selected,review)
        if not notes:
            return selected
        plan.service.records[-1]["eligible_reviews"] += 1
        for action,note in zip(menu[1:],notes[1:],strict=True):
            if (note["mean_relative_to_default"] >= -.06 and note["worst_relative_to_default"] >= -.18
                    and plan.supports(decision,action)):
                plan.service.records[-1]["action_changes"] += 1
                return decision.validate(action)
        return selected

    return patch.multiple(battle, _plan=choose, _score=see)


def evaluate(root,cards,rival,args,arm,spec):
    if arm == "frozen":
        return BASE_EVALUATE(root,cards,rival,args,arm,spec)
    if arm != "deepseek":
        raise ValueError("The strategic trial compares frozen and deepseek")
    play = lab85.play

    def observed(experiment,catalog,seed,seat,rival,opponent,indexed,candidate):
        service = providers.Service(args.deepseek,getenv("DEEPSEEK_API_KEY"),limit=1)
        try:
            plan = StrategicPreview(candidate.preview,service)
            candidate.preview = plan
            with enact(candidate.battle,plan):
                game = play(experiment,catalog,seed,seat,rival,opponent,indexed,candidate)
            game["strategy_api"] = service.records
            return game
        finally:
            service.close()

    with patch.object(lab85,"play",observed):
        return BASE_EVALUATE(root,cards,rival,args,"frozen",spec)


def snapshot(*params):
    return BASE_SNAPSHOT(*params) | {"strategy_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
        "strategy":"one Preview objective can break later near-ties with a checked public rollout"}


if __name__ == "__main__":
    with patch.object(study,"evaluate_arm",evaluate),patch.object(study,"snapshot",snapshot):
        study.main()
