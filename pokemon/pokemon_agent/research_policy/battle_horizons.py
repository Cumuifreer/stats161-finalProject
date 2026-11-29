"""Build future tactical labels from each seat's ordinary Showdown requests."""

import numpy as np

from ..game import BATTLE


HORIZONS = (1, 3)
TARGETS = ("own_hp_lost", "own_faints", "opponent_faints")


def own_hp(pokemon):
    condition = pokemon["condition"].split()[0]
    if condition == "0":
        return 0.
    current, maximum = map(int, condition.split("/"))
    if maximum <= 0 or not 0 <= current <= maximum:
        raise ValueError(f"Invalid own HP in a Showdown request: {condition}")
    return current / maximum


def position(decision, seat, evidence):
    if decision.phase != BATTLE or evidence["force_switch"]:
        return None
    request = evidence["own_proxy"]["pivot"]["request"]
    side = request["side"]
    if side["id"] != seat or len(side["pokemon"]) != 4:
        raise ValueError("Battle horizons need the player's four selected Pokémon")
    own_faints = opponent_faints = 0
    for row in evidence["protocol_log"]:
        if row.startswith("|faint|"):
            if row[7:9] == seat:
                own_faints += 1
            else:
                opponent_faints += 1
    hp = sum(map(own_hp, side["pokemon"])) / 4
    return int(decision.observation["turn"]), np.asarray((hp, own_faints, opponent_faints), dtype=np.float32)


def targets(turn, current, timeline):
    """Compare exact regular-turn requests. Horizons ending in a short game are censored."""
    values = np.zeros((len(HORIZONS), len(TARGETS)), dtype=np.float32)
    observed = np.zeros(len(HORIZONS), dtype=bool)
    for i, step in enumerate(HORIZONS):
        future = timeline.get(turn + step)
        if future is not None:
            values[i] = (current[0] - future[0], (future[1] - current[1]) / 4, (future[2] - current[2]) / 4)
            observed[i] = True
    return values, observed
