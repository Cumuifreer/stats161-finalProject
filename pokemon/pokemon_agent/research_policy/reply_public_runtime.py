"""Apply a calibrated reply distribution to the frozen search's public hypotheses."""

from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from ..draft_league import read
from ..features import BattleEncoder
from ..planning_refine import mix_replies
from ..search import _key
from .joint_reply_net import JointReplyNetwork
from .reply_public_data import menu_distribution
from .response_coverage import public_history
from .terminal_gate_audit import digest


MODEL_RESERVE_SECONDS = .10


def artifact(path):
    training, assessment = path / "training.json", path / "audit.json"
    report, held = read(training), read(assessment)
    if not held["qualified"] or held["training_sha256"] != digest(training):
        raise ValueError("Use a locked reply model that qualified on development data")
    design, = (Path(source) for source, sha in report["fit_inputs"].items() if sha == report["design_sha256"])
    if digest(design) != report["design_sha256"]:
        raise ValueError("The registered reply model design changed")
    spec = read(design)
    name = spec["candidate"]
    state = report["models"][name]
    weight = path / name / "selected.pt"
    if digest(weight) != state["selected_sha256"]:
        raise ValueError("The qualified reply model weights changed")
    return spec, state, weight, (training, assessment, design, weight)


def lock(path):
    spec, _, _, files = artifact(path)
    folder = Path(__file__).parent
    implementation = [Path(__file__), folder / "reply_public_data.py", folder / "joint_reply_net.py",
                      folder / "response_coverage.py", folder.parent / "search85.py",
                      folder.parent / "planning_refine.py", folder.parent / "features.py"]
    return {"inputs": {str(path): digest(path) for path in (*files, *implementation)},
            "mix_share": spec["learned_share"], "last_turn": spec["window"], "shadow_preserves_reply": True}


class ReplyReview:
    def __init__(self, path):
        torch.set_num_threads(1)
        config, trained, weights, _ = artifact(path)
        self.model = JointReplyNetwork(**trained["architecture"]).eval()
        self.model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        self.share = config["learned_share"]
        self.window = config["window"]

    @torch.inference_mode()
    def probabilities(self, features):
        state = torch.as_tensor(features.state, dtype=torch.float32)[None]
        actions = torch.as_tensor(np.asarray(features.actions), dtype=torch.float32)[None]
        return self.model(state, actions)[0].softmax(0).tolist()


@contextmanager
def attach(battle, review, counts, *, act):
    if battle.proxy is None:
        raise ValueError("Reply refinement requires the frozen public opponent proxy")
    encoder = BattleEncoder(battle.profiles)
    original, forecast = battle._world, battle.proxy.forecast
    observed = None

    def observe(enemy, foe, rosters, view, log, deadline):
        nonlocal observed
        observed = enemy
        return forecast(enemy, foe, rosters, view, log, deadline)

    def world(decision, seat, foe, evidence, rosters, team, index, expected, deadline):
        nonlocal observed
        observed = None
        baseline = original(decision, seat, foe, evidence, rosters, team, index, expected, deadline)
        if baseline is None or observed is None or decision.observation["turn"] > review.window:
            return baseline
        if perf_counter() + MODEL_RESERVE_SECONDS >= deadline:
            counts["clock_skip"] += 1
            return baseline
        original_replies, distributions = baseline
        _, replies, weights = original_replies
        start = perf_counter()
        try:
            history = public_history(rosters[seat], seat, evidence["events"])
            features = encoder.encode(observed, history=history)
            if sorted(features.action_indices) != list(range(len(observed.actions))):
                counts["projection_miss"] += 1
                return baseline
            menu = [observed.actions[j] for j in features.action_indices]
            anchor = menu_distribution(battle, distributions, menu)
            learned = review.probabilities(features)
            mixed = {_key(action): (1 - review.share) * original + review.share * score
                     for action, original, score in zip(menu, anchor, learned, strict=True)}
            selected, mass = mix_replies(observed, replies, weights,
                                         [mixed[_key(a)] for a in observed.actions], 1., limit=len(replies))
        except (ValueError, KeyError, IndexError, RuntimeError):
            counts["projection_miss"] += 1
            return baseline
        finally:
            elapsed = round((perf_counter() - start) * 1e6)
            counts["review_us"] += elapsed
            counts["inference_calls"] += 1
            counts["maximum_review_us"] = max(elapsed, counts["maximum_review_us"])
        if perf_counter() + .04 >= deadline:
            counts["clock_skip"] += 1
            return baseline
        counts["supported"] += 1
        counts["would_change_reply_set"] += set(map(_key, selected)) != set(map(_key, replies))
        if not act:
            return baseline
        counts["applied_distribution"] += 1
        return (index, selected, mass), distributions

    with (patch.object(battle, "_world", world), patch.object(battle.proxy, "forecast", observe)):
        yield
