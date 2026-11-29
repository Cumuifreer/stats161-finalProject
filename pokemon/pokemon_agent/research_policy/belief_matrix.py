"""Protect a frozen choice with a simultaneous-move solution over public worlds."""

from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ..search import _key


ITERATIONS = 96
ADVERSARIAL_WEIGHT = .35
MAX_EXPECTED_LOSS = .035
MIN_SECURITY_GAIN = .12


def values(policy, worlds):
    expected = security = 0.
    for weight, matrix, prior in worlds:
        payoff = policy @ matrix
        expected += weight * float(payoff @ prior)
        security += weight * float(payoff.min())
    return expected, security


def solve(worlds, anchor):
    """Return an equal-menu mix, preserving the anchor when uncertainty is small."""
    total = sum(weight for weight, _, _ in worlds)
    worlds = [(weight / total, np.asarray(matrix), np.asarray(prior)) for weight, matrix, prior in worlds]
    size = worlds[0][1].shape[0]
    baseline = np.zeros(size)
    baseline[anchor] = 1.
    if size < 2:
        return baseline, None
    nominal = sum(weight * (matrix @ prior) for weight, matrix, prior in worlds)
    regrets = np.zeros(size)
    cumulative = np.zeros(size)
    for step in range(1, ITERATIONS + 1):
        mass = np.maximum(regrets, 0.)
        strategy = mass / mass.sum() if mass.any() else np.full(size, 1. / size)
        adversary = sum(weight * matrix[:, int((strategy @ matrix).argmin())] for weight, matrix, _ in worlds)
        payoffs = (1. - ADVERSARIAL_WEIGHT) * nominal + ADVERSARIAL_WEIGHT * adversary
        regrets += step * (payoffs - float(strategy @ payoffs))
        cumulative += step * strategy
    candidate = cumulative / cumulative.sum()
    expected_loss = float(nominal[anchor] - candidate @ nominal)
    if expected_loss > MAX_EXPECTED_LOSS:
        share = MAX_EXPECTED_LOSS / expected_loss
        candidate = share * candidate + (1. - share) * baseline
    base_expected, base_security = values(baseline, worlds)
    candidate_expected, candidate_security = values(candidate, worlds)
    change = {"expected": candidate_expected - base_expected, "security": candidate_security - base_security}
    if change["security"] < MIN_SECURITY_GAIN:
        return baseline, None
    return candidate, change


@contextmanager
def attach(battle, rng):
    original_plan, original_score, original_world = battle._plan, battle._score, battle._world
    worker_call = battle.worker.call
    tables, teams = {}, {}
    captured = None

    def observe_world(decision, seat, foe, evidence, rosters, team, number, expected, deadline):
        result = original_world(decision, seat, foe, evidence, rosters, team, number, expected, deadline)
        if result is not None:
            teams[number] = team
        return result

    def worker(command, **kwargs):
        nonlocal captured
        answer = worker_call(command, **kwargs)
        if command == "evaluate" and "matrix" in answer:
            captured = kwargs["replies"], answer["matrix"]
        return answer

    def score(world, seat, actions, seeds, deadline, depth):
        nonlocal captured
        captured = None
        result = original_score(world, seat, actions, seeds, deadline, depth)
        if depth == 2 and result is not None and captured is not None:
            number, replies, weights = world
            prior = dict(zip(map(_key, replies), weights, strict=True))
            exact_replies, matrix = captured
            probabilities = np.asarray([prior[_key(action)] for action in exact_replies])
            tables[number] = actions, np.mean(matrix, axis=2), probabilities / probabilities.sum()
        return result

    def plan(*args, **kwargs):
        tables.clear()
        teams.clear()
        started = perf_counter()
        chosen = original_plan(*args, **kwargs)
        decision = args[0]
        clock = (decision.seconds_left or 50.) - 1.
        if not tables or perf_counter() - started + .025 > min(battle.move_budget, clock):
            return chosen
        actions = next(iter(tables.values()))[0]
        if chosen not in actions:
            return chosen
        samples = [(battle.pending[teams[number]][0], matrix, prior)
                   for number, (options, matrix, prior) in tables.items()
                   if options == actions and number in teams and teams[number] in battle.pending]
        if not samples:
            return chosen
        start = perf_counter()
        mixture, change = solve(samples, actions.index(chosen))
        battle.counts["belief_matrix_calls"] += 1
        battle.counts["belief_matrix_us"] += round((perf_counter() - start) * 1_000_000)
        if change is None or perf_counter() - started >= min(battle.move_budget, clock):
            return chosen
        battle.counts["belief_matrix_mixes"] += 1
        battle.counts["belief_matrix_expected_units"] += round(change["expected"] * 1_000_000)
        battle.counts["belief_matrix_security_units"] += round(change["security"] * 1_000_000)
        actual = rng.choices(actions, weights=mixture)[0]
        battle.counts["belief_matrix_changes"] += actual != chosen
        return actual

    with (patch.object(battle, "_plan", plan), patch.object(battle, "_score", score),
          patch.object(battle, "_world", observe_world), patch.object(battle.worker, "call", worker)):
        yield
