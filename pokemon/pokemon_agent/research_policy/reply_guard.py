"""Reserve a reply slot for tactical counters absent from the opponent prior."""

from contextlib import contextmanager
from random import Random
from statistics import fmean
from time import perf_counter
from unittest.mock import patch

from ..joint import TurnForecast
from ..public_planning import _diverse, _ordered
from ..sim import fingerprint
from ..tactics import SLOTS, tactical_actions


OWN_PROBES = 3
REPLY_PROBES = 24
MIN_PRESSURE_GAIN = .16
MAX_AVERAGE_LOSS = .18
EXPERT_SECONDS = .075
CHECK_SECONDS = .165
CONFIRMED_GAIN = .12


def own_probes(decision, profiles):
    ranked = tactical_actions(decision, card_profiles=profiles)
    return _diverse(_ordered(ranked), OWN_PROBES)


def missing_counter(decision, profiles, actor_roster, ours, replies, deadline):
    """Find a viable reply that punishes a plausible choice missed by the screen."""
    board = decision.observation
    if not ours or not all(board["active"]) or not all(board["opponents"]) or len(replies) < 2:
        return None
    forecast = TurnForecast(decision, profiles, actor_roster, set())
    probes = [tuple(action[slot] for slot in SLOTS) for action in ours]

    def values(action):
        pair = [action[slot] for slot in SLOTS]
        return [forecast._evaluate([*pair, *probe])[0] for probe in probes]

    reference = [values(action) for action in replies]
    ceiling = [max(column) for column in zip(*reference, strict=True)]
    threshold = max(map(fmean, reference)) - MAX_AVERAGE_LOSS
    options = _diverse(_ordered(tactical_actions(decision, card_profiles=profiles)), REPLY_PROBES)
    best, advantage = None, MIN_PRESSURE_GAIN
    for action in options:
        if perf_counter() >= deadline:
            return best
        if action in replies:
            continue
        vector = values(action)
        gain = max(value - current for value, current in zip(vector, ceiling, strict=True))
        if gain > advantage and fmean(vector) >= threshold:
            best, advantage = action, gain
    return best


def install_reply(replies, weights, reply, width):
    index = min(width, len(replies)) - 1
    current, mass = list(replies), list(weights)
    if reply in current:
        source = current.index(reply)
        if source <= index:
            return current, mass
        current[index], current[source] = current[source], current[index]
        mass[index], mass[source] = mass[source], mass[index]
    else:
        current[index] = reply
    return current, mass


def draw_seeds(seat, events, stream, count):
    rng = Random(fingerprint(["reply-guard-v1", stream, seat, events]))
    return [[rng.randrange(65536) for _ in range(4)] for _ in range(count)]


def exact_risk(worker, seat, world, probes, replies, candidate, seeds, deadline):
    remaining = 1000. * (deadline - perf_counter())
    if remaining <= 0:
        return None
    result = worker.call("evaluate", seat=seat, world=world, ours=probes, replies=[*replies, candidate],
                         seeds=seeds, planning=1, interaction=True, spread_hp=True, budget_ms=remaining)
    if "matrix" not in result:
        return None
    deltas = [min(map(fmean, row[:-1])) - fmean(row[-1]) for row in result["matrix"]]
    return {"max_added_risk": max(deltas), "mean_added_risk": fmean(deltas)}


@contextmanager
def attach(battle):
    original_world = battle._world
    original_proxy = battle.proxy.forecast
    capture = [None]

    def forecast(enemy, *args, **kwargs):
        capture[0] = enemy
        return original_proxy(enemy, *args, **kwargs)

    def world(decision, seat, foe, evidence, rosters, team, number, expected, deadline):
        capture[0] = None
        result = original_world(decision, seat, foe, evidence, rosters, team, number, expected, deadline)
        # Keep time for the existing rollouts. The guard is computed only on
        # worlds the ordinary planner successfully rebuilt from public history.
        start = perf_counter()
        if result is None or capture[0] is None or start + .22 >= deadline:
            return result
        (world_id, replies, weights), distributions = result
        width = 4 if len(decision.actions) > 18 else len(replies)
        probes = own_probes(decision, battle.profiles)
        candidate = missing_counter(capture[0], battle.profiles, rosters[seat], probes, replies[:width],
                                    min(start + EXPERT_SECONDS, deadline - .18))
        elapsed = perf_counter() - start
        battle.counts["reply_guard_calls"] += 1
        battle.counts["reply_guard_us"] += round(elapsed * 1_000_000)
        start = perf_counter()
        if candidate is None or start + .21 >= deadline:
            return result
        battle.counts["reply_guard_nominated"] += 1
        draws = draw_seeds(seat, evidence["events"], "screen", 2)
        confirmed = exact_risk(battle.worker, seat, world_id, probes, replies[:width], candidate,
                               draws, min(start + CHECK_SECONDS, deadline - .18))
        battle.counts["reply_guard_check_us"] += round((perf_counter() - start) * 1_000_000)
        if confirmed is None:
            battle.counts["reply_guard_check_failed"] += 1
            return result
        if confirmed["max_added_risk"] < CONFIRMED_GAIN or perf_counter() + .18 >= deadline:
            return result
        replies, weights = install_reply(replies, weights, candidate, width)
        battle.counts["reply_guard_insertions"] += 1
        return (world_id, replies, weights), distributions

    with patch.object(battle.proxy, "forecast", forecast), patch.object(battle, "_world", world):
        yield
