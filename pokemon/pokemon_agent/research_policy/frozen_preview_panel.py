"""Collect paired Preview outcomes from the frozen Battle policy and Joint."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from .. import lab85, quicksilver80
from ..blind85 import used_pools
from ..combination_preview import preview_snapshot
from ..draft_last_pick import sample_game
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..game import BATTLE, BATTLE_BANK, DECISION_LIMIT, PREVIEW, ident
from ..joint import JointPolicy
from ..policy import heuristic
from ..preview85 import independent_draws, reverse_view
from ..research_learn80 import draft_matches
from ..sim import SEATS, _draft, play_battle
from ..tactics import tactical_actions
from .native_preview_search import ANCHOR, lineup_order, opponent_worlds
from .pikapro_league import load_policy
from .pikapro_matches import export_team
from .pikapro_paired_lineups import LineupMenu
from .pikapro_portable import machine_key, native, wheel
from .pikapro_selfplay import shared_actions, simulation
from .terminal_gate_audit import digest


SPECIFICATION = Path("checkpoints/research80/draft-bundles-candidate.json")
PREVIEW_CHECKPOINT = Path("checkpoints/research-learn80/preview-outcome-v1")
STYLES = ("ace-code", "joint")
MENU_SLOTS = (0, 1, 6)


def prepare(root, cards, candidate, experiment, indexed, runtime, menu_model):
    package, rl, allowed = runtime
    pool, first, _ = sample_game(cards, root)
    strong = SEATS[root % len(SEATS)]
    rosters = _draft(pool, first, lambda seat, decision: candidate.draft(decision) if seat == strong
                     else heuristic(decision))
    decision = preview_snapshot(rosters, [54, 135, 58, 200], experiment.league.engine)["p1"]
    reverse = reverse_view(decision, indexed)
    forecast, weights = candidate.preview.lead_prior.scenarios(
        reverse, candidate.preview.matchup.proposals(reverse, top=4), tactical_actions(reverse))
    prior = tuple(zip(forecast, weights, strict=True))
    alternatives, _ = opponent_worlds(prior, 4)
    if len(alternatives) < len(STYLES):
        raise ValueError("The public forecast does not cover the continuation schedule")
    seeds = independent_draws(decision, "frozen-preview-training-v1", len(STYLES))
    teams = [package.pack(export_team(rosters[seat]), "gen9vgc") for seat in SEATS]
    env = simulation(rl, 1, [teams], 1, root)
    step = env.reset(seed=root)
    obs = step.obs[0, 0].copy()
    with torch.inference_mode():
        logits = menu_model(torch.from_numpy(obs).unsqueeze(0))[0]
        proposed = LineupMenu(env.space, allowed)(logits)[0, list(MENU_SLOTS)].tolist()
    slots = {ident(card["species"]): index for index, card in enumerate(rosters["p1"])}
    options = {lineup_order(action, slots): action for action in decision.actions}
    own = []
    for index in proposed:
        action = allowed[index]
        if not step.masks[0, 0, action]:
            raise ValueError("The training menu lost a projected legal lineup")
        order = tuple(env.space.preview_order(int(action - env.space.joint_size)))
        own.append(decision.validate(options[order]))
    return {"obs": obs, "indices": proposed, "rosters": rosters, "forecast": prior, "own": own,
            "rival": alternatives[:len(STYLES)], "seeds": seeds}


def continuation(experiment, candidate, case, own, opposing, seed, style):
    number = int.from_bytes(b"".join(part.to_bytes(2, "big") for part in seed), "big")
    opponent = candidate.preview.reviewer.models[style] if style != "joint" else JointPolicy(experiment.profiles)
    if style != "joint":
        opponent.setup(number, "p2", "p1")
    policies = {"p1": candidate, "p2": opponent}
    clocks = defaultdict(float)
    moves = Counter()

    def choose(seat, decision, view):
        before = perf_counter()
        if decision.phase == PREVIEW:
            action = decision.validate(own if seat == "p1" else opposing)
            if seat == "p1":
                candidate.battle.observe_preview(decision, action)
                candidate.battle.opening_forecast = case["forecast"]
            elif style == "joint":
                opponent.observe(decision)
            return action
        left = min(DECISION_LIMIT[BATTLE], BATTLE_BANK - clocks[seat])
        decision = replace(decision, seconds_left=left, bank_seconds_left=BATTLE_BANK - clocks[seat])
        if seat == "p1":
            action = candidate.choose_with_public_history(decision, seat, view.get("search"))
        elif style == "joint":
            action = opponent(decision)
        else:
            action = opponent.choose(decision, view)
        elapsed = perf_counter() - before
        if elapsed >= left:
            raise TimeoutError("A teacher decision exceeded the Battle clock")
        clocks[seat] += elapsed
        moves[seat] += 1
        return decision.validate(action)

    winner = play_battle(experiment.league.engine, case["rosters"], policies, number, seed, choose)
    return (.5 if winner is None else float(winner == "p1")), clocks["p1"], moves["p1"]


def collect_shard(roots, cards, args, spec):
    torch.set_num_threads(1)
    package, rl, _ = native(args.source, args.runtime)
    allowed = shared_actions(package.ActionSpace("gen9vgc"))
    actor = load_policy(ANCHOR, allowed, "cpu")[0].eval()
    runtime = package, rl, allowed
    data, details = {}, {}
    settings = (args.ace_trainer, spec["variant"], spec["preview"], None, None, spec["draft_review"],
                spec["full_preview"], Path(spec["lead_model"]), Path(spec["action_model"]),
                spec["deep_preview"], args.quicksilver, spec["research80"])
    branches = len(STYLES) * len(MENU_SLOTS)

    def play(experiment, catalog, root, seat, rival, external, indexed, candidate):
        if seat != "p1":
            return {}
        if root not in data:
            data[root] = prepare(root, cards, candidate, experiment, indexed, runtime, actor)
            details[root] = {"frozen": [], "joint": [], "seconds": 0., "decisions": 0}
        case, row = data[root], details[root]
        world, index = divmod(len(row["frozen"]), len(MENU_SLOTS))
        pair = case["own"][index], case["rival"][world], case["seeds"][world], STYLES[world]
        score, seconds, moves = continuation(experiment, candidate, case, *pair)
        fast = candidate.preview.reviewer._play(case["rosters"], *pair, perf_counter() + 15.)
        row["frozen"].append(score)
        row["joint"].append(fast)
        row["seconds"] += seconds
        row["decisions"] += moves
        if len(row["frozen"]) == branches:
            path = args.output / "samples" / f"{root}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.savez_compressed(stream, obs=case["obs"], menu=case["indices"],
                                    frozen=np.asarray(row["frozen"], dtype=np.float32).reshape(2, 3),
                                    joint=np.asarray(row["joint"], dtype=np.float32).reshape(2, 3))
            row.update({"sha256": digest(path),
                        "rosters": {s: [card["card_id"] for card in r] for s, r in case["rosters"].items()},
                        "menu": case["own"], "opposition": case["rival"], "seeds": case["seeds"]})
            save(args.output / "samples" / f"{root}.json", row)
            print(f"Finished terminal label pool {root}", flush=True)
        return {}

    # The league constructs a fresh planner for every occurrence while reusing
    # its simulator and proxy processes throughout the shard.
    repeated = [root for root in roots for _ in range(branches)]
    with patch.object(lab85, "play", play):
        draft_matches.evaluate(repeated, cards, ["ace-code"], *settings,
                               checkpoint=PREVIEW_CHECKPOINT, battle_checkpoint=None)
    return details


def run(args):
    if args.output.exists() or min(args.train, args.held, args.workers) < 1:
        raise ValueError("Use new output paths and positive case counts")
    cards, spec = read(CATALOG), read(SPECIFICATION)
    roots = list(range(args.seed, args.seed + args.train + args.held))
    pools = pools_for(cards, roots)
    if any(not set(pools.values()).isdisjoint(used_pools(cards, path))
           for path in (Path("."), *args.prior_workspace)):
        raise ValueError("The panel needs distinct new training and held pools")
    files = (Path(__file__), ANCHOR, ANCHOR.parent / "config.json", SPECIFICATION,
             PREVIEW_CHECKPOINT / "config.json", PREVIEW_CHECKPOINT / "state_dict.pt",
             *(Path(__file__).with_name(name) for name in ("native_preview_search.py", "preview_forecast_coverage.py",
                                                          "pikapro_paired_lineups.py", "pikapro_portable.py")))
    wheel_sha = wheel(args.source, machine_key())["sha256"]

    def snapshot():
        return {str(path): digest(path) for path in files} | {"policy": quicksilver80.freeze(
                args.ace_trainer, args.quicksilver, spec, len(roots), False, ["ace-code"], args.workers, cards)}

    locked = snapshot()
    save(args.output / "registration.json", {"pools": pools,
         "split": {name: {str(root): pools[str(root)] for root in group} for name, group in
                   (("train", roots[:args.train]), ("held", roots[args.train:]))},
         "inputs": locked, "styles": STYLES, "menu_slots": MENU_SLOTS, "wheel_sha256": wheel_sha,
         "collection": "frozen Draft versus heuristic with seat alternation; branch choices and RNG from public Preview",
         "api_attempts": 0})
    rows = {}
    before = perf_counter()
    for shard in parallel(collect_shard, roots, args.workers, cards, args, spec):
        rows.update(shard)
    if rows.keys() != set(roots) or snapshot() != locked:
        raise RuntimeError("A panel input changed or completed rows are missing")
    save(args.output / "report.json", {"pools": pools, "sample_sha256": {str(k): v["sha256"] for k, v in rows.items()},
         "games_per_executor": len(roots) * len(STYLES) * len(MENU_SLOTS),
         "frozen_battle_seconds": sum(v["seconds"] for v in rows.values()),
         "frozen_battle_decisions": sum(v["decisions"] for v in rows.values()),
         "wall_seconds": perf_counter() - before})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "ace-trainer", "quicksilver", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("seed", "train", "held", "workers"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--prior-workspace", action="append", type=Path, default=[])
    run(parser.parse_args())
