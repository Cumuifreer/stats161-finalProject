"""Capture and score the frozen planner's actual depth-two finalist menu."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from ..search import _key
from ..sim import FORMAT
from .pikapro_matches import agrees, choice_key, export_team
from .pikapro_parity import choice_text


SCORE_MARGIN = .20
MODEL_MARGIN = .14


def native_options(rl, allowed, indexed, roster, seat, evidence, options):
    public = evidence["protocol_log"]
    if any(line.startswith("|request|") for line in public):
        raise ValueError("The battle channel must contain only public history")
    request = evidence["own_proxy"]["pivot"]["request"]
    session = rl.ChannelSession(FORMAT, masks="joint", username=seat, hp="percent",
                                team=export_team([indexed[name] for name in roster]))
    session.feed_many(public)
    line = "|request|" + json.dumps(request, separators=(",", ":"))
    session.feed(line)
    if not session.needs_action:
        raise ValueError("The given Battle request is not active")
    obs = session.obs.copy()
    legal = np.flatnonzero(session.mask[allowed])
    want = [choice_key(choice_text(request, action)) for action in options]
    mapped = {}
    for index in legal:
        if not session.needs_action:
            session.feed(line)
        key = choice_key(session.choice([int(allowed[index])]))
        matches = [i for i, desired in enumerate(want) if key == desired]
        if not matches:
            matches = [i for i, desired in enumerate(want) if agrees(key, desired)]
        if len(matches) == 1:
            mapped.setdefault(matches[0], int(index))
        if len(mapped) == len(options):
            return obs, [mapped[j] for j in range(len(options))]
    raise ValueError("All confirmed options must project uniquely")


def finalize(chosen, passes):
    """Keep only the exact finalist list shared by the completed search worlds."""
    if not passes:
        return None
    options = passes[0][1]
    if len(options) < 2 or chosen not in options or any(p[1] != options for p in passes):
        return None
    pick = options.index(chosen)
    order = [pick, *(j for j in range(len(options)) if j != pick)]
    scores = np.asarray([[row[j] - row[pick] for j in order] for _, _, row in passes])
    if not np.isfinite(scores).all():
        return None
    return [options[j] for j in order], scores


@contextmanager
def attach(battle, rl, allowed, indexed, *, collector=None, model=None, review=None,
           terminal=None, counts=None, terminal_extra=0., terminal_turns=None):
    observe = collector is not None
    if sum(value is not None for value in (collector, model, review, terminal)) != 1:
        raise ValueError("Supply exactly one finalist collector, model or reviewer")
    need_worlds = observe or review is not None or terminal is not None
    if counts is None:
        counts = Counter()
    original_plan, original_score, original_call = battle._plan, battle._score, battle.worker.call
    worlds, confirms = {}, []

    def call(command, **data):
        result = original_call(command, **data)
        if command == "prepare" and "world" in data and "reason" not in result:
            worlds[data["world"]] = data
        return result

    def score(world, seat, actions, seeds, deadline, depth):
        values = original_score(world, seat, actions, seeds, deadline, depth)
        if depth == 2 and values is not None:
            confirms.append((world, actions, values))
        return values

    @torch.inference_mode()
    def plan(decision, seat, evidence, ranked, coarse):
        worlds.clear()
        confirms.clear()
        if terminal_turns is not None and decision.observation["turn"] not in terminal_turns:
            return original_plan(decision, seat, evidence, ranked, coarse)
        started = perf_counter()
        budget = battle.move_budget
        reserve = 0. if terminal_extra else .80 if terminal is not None else .08
        if not observe and reserve:
            battle.move_budget = budget - reserve
            if decision.seconds_left is not None:
                decision = replace(decision, seconds_left=max(.001, decision.seconds_left - reserve))
        try:
            chosen = original_plan(decision, seat, evidence, ranked, coarse)
        finally:
            battle.move_budget = budget
        if observe and not collector.accepts(decision.observation["turn"]):
            return chosen
        deadline = started + min(budget, (decision.seconds_left or 50.) - 1.)
        if terminal_extra:
            clocks = [clock for clock in (decision.seconds_left, decision.bank_seconds_left, 50.) if clock is not None]
            deadline = min(started + min(budget + terminal_extra, min(clocks) - 1.),
                           perf_counter() + terminal_extra)
        finalized = finalize(chosen, confirms)
        if finalized is None:
            counts["missing_finals"] += 1
            return chosen
        actions, scores = finalized
        if not observe and perf_counter() + .018 >= deadline:
            counts["budget"] += 1
            return chosen
        if not observe and not np.any((scores.mean(0)[1:] >= -SCORE_MARGIN) & (scores.min(0)[1:] >= -.40)):
            return chosen
        counts["candidate_frames"] += 1
        if need_worlds:
            labels = [(worlds[world[0]], world[1], world[2]) for world, _, _ in confirms if world[0] in worlds]
            if len(labels) != len(confirms):
                counts["missing_worlds"] += 1
                return chosen
        if terminal is not None:
            choice = terminal(actions, scores, labels, deadline, counts)
            if choice and perf_counter() < deadline:
                counts["changed"] += 1
                return decision.validate(actions[choice])
            return chosen
        try:
            obs, indices = native_options(rl, allowed, indexed, battle.our_roster, seat, evidence, actions)
        except (KeyError, ValueError, IndexError, StopIteration):
            counts["projection_miss"] += 1
            return chosen
        if observe:
            collector.add(decision, seat, actions, scores, obs, indices, labels)
            return chosen
        if model is False:
            return chosen
        start = perf_counter()
        if review is None:
            values = model(torch.as_tensor(obs).unsqueeze(0))[0][0, indices].cpu().numpy()
            threshold = MODEL_MARGIN
        else:
            values = review(obs, indices, scores, seat, labels)
            threshold = review.threshold
        counts["inference_us"] += round((perf_counter() - start) * 1e6)
        usable = (scores.mean(0) >= -SCORE_MARGIN) & (scores.min(0) >= -.40)
        revised = np.where(usable & np.isfinite(values), values - values[0], -np.inf)
        choice = int(revised.argmax())
        if perf_counter() < deadline and choice and revised[choice] >= threshold:
            if review is not None and not review.act:
                counts["shadow_would_change"] += 1
                return chosen
            counts["changed"] += 1
            return decision.validate(actions[choice])
        return chosen

    capture = patch.object(battle.worker, "call", call) if need_worlds else nullcontext()
    with capture, patch.multiple(battle, _score=score, _plan=plan):
        yield
