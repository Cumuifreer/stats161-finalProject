"""Generate complete, offline frozen-policy development traces for training."""

from pathlib import Path
from unittest.mock import patch

from .. import lab85, strength
from ..game import BATTLE
from ..research_ai85 import study
from .terminal_gate_audit import digest


EVALUATE, SNAPSHOT = study.evaluate_arm, study.snapshot


def evaluate(root, cards, rival, args, arm, spec):
    if rival == lab85.QUICKSILVER_JEV:
        raise ValueError("Training trajectories use offline opponents")
    play, play_battle = lab85.play, strength.play_battle

    def record(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate):
        trace = []

        def route(engine, rosters, policies, root_seed, battle_seed, choose):
            def chosen(player, decision, view):
                action = choose(player, decision, view)
                if decision.phase == BATTLE and action is not None:
                    trace.append({"seat": player, "turn": decision.observation["turn"], "action": action})
                return action

            return play_battle(engine, rosters, policies, root_seed, battle_seed, chosen)

        with patch.object(strength, "play_battle", route):
            game = play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate)
        if len(trace) != sum(counts.get(BATTLE, 0) for counts in game["counts"].values()):
            raise RuntimeError("Some frozen-policy actions were lost from the training trace")
        game["trace"] = trace
        return game

    with patch.object(lab85, "play", record):
        return EVALUATE(root, cards, rival, args, arm, spec)


def snapshot(args, cards, spec):
    if lab85.QUICKSILVER_JEV in args.opponents:
        raise ValueError("Training trajectories use offline opponents")
    return SNAPSHOT(args, cards, spec) | {
        "training_observations": {"trace": "all valid Battle decisions, both seats",
                                  "implementation": digest(Path(__file__))}}


if __name__ == "__main__":
    with (patch.object(study, "ARMS", {"frozen": (False, False, False)}),
          patch.object(study, "evaluate_arm", evaluate), patch.object(study, "snapshot", snapshot)):
        study.main()
