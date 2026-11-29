"""Validate matched actual-policy game pairs and export isolated training labels."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE
from ..paired_stats import exact_cluster_interval
from ..sim import SEATS, fingerprint
from .battle_finalist_audit import check_match
from .battle_precision_data import screen
from .pikapro_entities import INPUTS, SLOT_CHOICES
from .real_terminal_pairs import ARMS, TURN_LIMIT, method
from .terminal_gate_audit import digest


def value(game):
    if game["winner"] not in (*SEATS, None):
        raise ValueError("A match has an invalid winner")
    return .5 if game["winner"] is None else float(game["winner"] == game["actor"])


def trace_keys(game):
    trace = game["trace"]
    if Counter(row["seat"] for row in trace) != {seat: totals[BATTLE] for seat, totals in game["counts"].items()}:
        raise ValueError("The complete Battle trace is missing decisions")
    result = {(row["round"], row["seat"]): row for row in trace}
    rounds = [row["round"] for row in trace]
    if len(result) != len(trace) or rounds != sorted(rounds):
        raise ValueError("The requests must be ordered and unique")
    return result


def audit_target(reference, control, alternate):
    keys = trace_keys(reference)
    branches = [trace_keys(game) for game in (control, alternate)]
    target = reference["target"]
    if target is None:
        return None
    actor, round_no, turn = reference["actor"], target["round"], target["turn"]
    actions, indices = target["actions"], target["indices"]
    scores = np.asarray(target["search"])
    if (len(actions) != 2 or actions[0] == actions[1] or len(indices) != 2 or len(set(indices)) != 2
            or any(type(i) is not int or not 0 <= i < SLOT_CHOICES**2 for i in indices)
            or not 1 <= target["rank"] <= target["eligible_alternates"] <= 2 or not 1 <= turn <= TURN_LIMIT
            or np.asarray(target["obs"]).shape != (INPUTS,) or not np.isfinite(target["obs"]).all()
            or scores.ndim != 2 or scores.shape[1] != 2 or not len(scores)
            or not np.isfinite(scores).all() or not (scores[:, 0] == 0).all() or screen(scores) != [0, 1]
            or any(keys[(round_no, seat)]["turn"] != turn for seat in SEATS)
            or keys[(round_no, actor)]["action"] != actions[0]):
        raise ValueError("The sampled legal pair does not match the source menu")
    menu, rank = target["menu"], target["rank"]
    menu_length = 1 + target["eligible_alternates"]
    menu_scores = np.asarray(menu["search"])
    if (len(menu["actions"]) != menu_length or len(menu["indices"]) != menu_length
            or len(set(menu["indices"])) != menu_length
            or any(type(i) is not int or not 0 <= i < SLOT_CHOICES**2 for i in menu["indices"])
            or menu_scores.shape != (scores.shape[0], menu_length) or not np.isfinite(menu_scores).all()
            or screen(menu_scores) != list(range(menu_length)) or target["propensity"] != 1 / (menu_length-1)
            or [menu["actions"][0], menu["actions"][rank]] != actions
            or [menu["indices"][0], menu["indices"][rank]] != indices
            or not np.array_equal(menu_scores[:, [0, rank]], scores)):
        raise ValueError("The sampled action must have the registered probability on its full candidate menu")
    # The full simultaneous batch remains fixed except for the actor's one alternative.
    prefix = {key: row for key, row in keys.items() if key[0] <= round_no}
    for replay, treatment in zip(branches, (0, 1), strict=True):
        expected = {key: row.copy() for key, row in prefix.items()}
        expected[(round_no, actor)]["action"] = actions[treatment]
        if [(key, row) for key, row in replay.items() if key[0] <= round_no] != list(expected.items()):
            raise ValueError("The application changed requests or opposing moves in the fixed prefix")
    control_value, treatment_value = value(control), value(alternate)
    return target | {"seat": actor, "outcomes": [control_value, treatment_value],
                     "gap": treatment_value - control_value, "source_outcome": value(reference)}


def read_panel(folder, panel, design_path, cards, seen):
    reg_path, matches_path = (folder / name for name in ("registration.json", "matches.json"))
    registration, complete = read(reg_path), read(matches_path)
    pool_map = pools_for(cards, range(panel["seed"], panel["seed"] + panel["pairs"]))
    lock = registration["frozen"]["real_terminal_pairs"]
    if (registration["panel"] != panel or registration["pools"] != pool_map or complete["pools"] != pool_map
            or registration["max_api_attempts"] or lock["method"] != method()
            or lock["inputs"].get(str(design_path)) != digest(design_path)
            or any(digest(Path(p)) != h for p, h in lock["inputs"].items())
            or registration["frozen"]["opponents"] != [panel["opponent"]]
            or registration["frozen"]["arms"] != ARMS
            or not seen.isdisjoint(pool_map.values())
            or fingerprint(list(pool_map.values())) != panel["pool_order_sha256"]):
        raise ValueError("The completed panel differs from its registration")
    seen.update(pool_map.values())
    matches = complete["records"]
    if list(matches) != ARMS or any(group.keys() != pool_map.keys() for group in matches.values()):
        raise ValueError("The completed panel must cover every preregistered pool and arm")
    files = {path.as_posix(): digest(path) for path in (reg_path, matches_path)}
    showdown_clock = {arm: [] for arm in ARMS}
    matrix = np.zeros((len(pool_map), 3), dtype=int)
    conditional, labels, cpu = Counter(), [], 0.
    for i, (root, pool) in enumerate(pool_map.items()):
        path = folder / "batches" / f"{root}.json"
        raw = read(path)
        files[path.as_posix()] = digest(path)
        cpu += raw["python_cpu"]
        by_arm = []
        for j, arm in enumerate(ARMS):
            pair = matches[arm][root][panel["opponent"]]
            if pair != raw[arm] or len(pair) != 2 or {game["actor"] for game in pair} != set(SEATS):
                raise ValueError("A raw pair differs from its panel or is missing a seat")
            if any(game["candidate_api"] or game["opponent"] != panel["opponent"] for game in pair):
                raise ValueError("The panel contains a different opponent or an API call")
            for game in pair:
                showdown_clock[arm].extend(game["clocks"][game["actor"]][BATTLE])
            matrix[i, j] = sum(value(game) == 1 for game in pair)
            by_arm.append({game["actor"]: game for game in pair})
        for seat in SEATS:
            anchor, control, alternate = [group[seat] for group in by_arm]
            for game in (anchor, control, alternate):
                check_match(anchor, game)
            label = audit_target(anchor, control, alternate)
            if label is not None:
                labels.append(label | {"pool": pool, "opponent": panel["opponent"]})
                conditional["same_outcome"] += label["gap"] == 0
                conditional["alternate_improved"] += label["gap"] > 0
                conditional["alternate_harmed"] += label["gap"] < 0
                conditional["control_source_winner_changed"] += value(control) != value(anchor)
            else:
                conditional["no_eligible_menu"] += 1
    conditional["targets"] = len(labels)
    stats = {arm: {"games": len(pool_map)*2, "wins": int(matrix[:, i].sum()),
                   "pool_ci95_conservative": exact_cluster_interval(matrix[:, i].tolist()),
                   "battle_p95_ms": float(np.quantile(showdown_clock[arm], .95))} for i, arm in enumerate(ARMS)}
    report = {"opponent": panel["opponent"], "fold": panel["fold"], "pools": len(pool_map),
              "arms": stats, "contrasts": dict(conditional), "wall_seconds": complete["wall_seconds"],
              "python_cpu_seconds": cpu}
    return labels, report, matrix, files, pool_map


def paired(matrices, rng):
    total = sum(len(matrix) for matrix in matrices) * 2
    wins = sum(matrix.sum(0) for matrix in matrices)
    samples = sum(matrix[rng.integers(0, len(matrix), size=(12000, len(matrix)))].sum(1) for matrix in matrices)
    result = {}
    for key, j, k in (("alternate_vs_control", 2, 1), ("control_vs_source", 1, 0)):
        values = (samples[:, j] - samples[:, k]) / total
        result[key] = {"difference": float((wins[j] - wins[k]) / total),
                       "pool_ci95": np.quantile(values, [.025, .975]).tolist()}
    return result


def run(args):
    design = read(args.design)
    if (args.output.exists() or args.labels.exists() or design["arms"] != ARMS
            or design["api_attempts"] or design["method"] != method()):
        raise ValueError("Use fresh outputs on the preregistered zero-API comparison")
    cards = read(CATALOG)
    seen, reports, matrices, sources, pools = set(), {}, [], {}, {}
    data = {"train": [], "held": [], "smoke": []}
    rng = np.random.default_rng(96016)
    for name, panel in design["groups"].items():
        labels, stats, matrix, files, group_pools = read_panel(args.design.parent / name, panel, args.design, cards, seen)
        data[panel["fold"]].extend(labels)
        reports[name] = stats | {"paired": paired([matrix], rng)}
        matrices.append(matrix)
        sources.update(files)
        pools.update({f"{name}/{root}": value for root, value in group_pools.items()})
    if set(pools.values()) != seen or not len(seen):
        raise ValueError("Failed to identify independent pool blocks")
    save(args.labels, {"rows": data, "pools": {fold: [sha for key, sha in pools.items()
                                                     if design["groups"][key.split("/")[0]]["fold"] == fold]
                                             for fold in data},
                       "design_sha256": digest(args.design)})
    total = sum((matrix.sum(0) for matrix in matrices), start=np.zeros(3, dtype=int))
    report = {"groups": reports, "wins": dict(zip(ARMS, total.tolist(), strict=True)), "games_per_arm": 2*len(seen),
              "full_games": 2*len(seen)*len(ARMS), "paired": paired(matrices, rng), "pools": pools,
              "labels": {key: len(rows) for key, rows in data.items()}, "inputs": sources,
              "scope": "development matched observed continuations; never final acceptance",
              "api_attempts": 0, "final_blind_matches": 0, "labels_sha256": digest(args.labels)}
    save(args.output, report)
    print(report["wins"], report["labels"], report["paired"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "output", "labels"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
