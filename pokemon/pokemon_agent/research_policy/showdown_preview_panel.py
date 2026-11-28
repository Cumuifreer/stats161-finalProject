"""Label the entire deployed Preview menu through the real Showdown player channel."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..blind85 import used_pools
from ..draft_last_pick import sample_game
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..game import BATTLE, BATTLE_BANK, DECISION_LIMIT, PREVIEW, ident, make_decision
from ..joint import JointPolicy
from ..policy import heuristic
from ..preview85 import independent_draws
from ..sim import FORMAT, SEATS, Showdown, _draft, play_battle
from ..tactics import load_card_profiles
from .native_preview_search import ALTERNATE, ANCHOR
from .pikapro_league import load_policy
from .pikapro_matches import LearnedCourse, VisibleChannel, choice_key
from .pikapro_paired_lineups import LineupMenu
from .pikapro_parity import choice_text
from .pikapro_portable import machine_key, native, wheel
from .pikapro_selfplay import shared_actions
from .terminal_gate_audit import digest


EXECUTORS = ("joint", "ppo")
CORE_MENU = (0, 1, 6)


@torch.inference_mode()
def menu_for(view, indexed, rl, allowed, space, menu, model):
    seat = view["seat"]
    decision = make_decision(PREVIEW, view["raw"], view["templates"], seat)
    channel = VisibleChannel(rl, indexed)
    request = channel.receive(decision, seat, view["search"])
    session = channel.session
    obs = session.obs.copy()
    logits = model(torch.from_numpy(obs).unsqueeze(0))[0]
    indices = menu(logits)[0].numpy()
    projected = {choice_key(choice_text(request, action)): action for action in decision.actions}
    if not session.mask[allowed[indices]].all():
        raise ValueError("A candidate is outside the player's legal Preview mask")
    orders = [tuple(slot + 1 for slot in space.preview_order(int(index - space.joint_size)))
              for index in allowed[indices]]
    keys = [(order[:2], frozenset(order[2:])) for order in orders]
    if len(set(keys)) != len(keys) or not set(keys).issubset(projected):
        raise ValueError("A native menu does not map onto distinct Showdown actions")
    top = logits[0].masked_fill(~torch.from_numpy(session.mask[allowed]), -torch.inf).argmax().item()
    if keys[0] != choice_key(session.choice([int(allowed[top])])):
        raise ValueError("The menu incumbent differs from the deployed Preview incumbent")
    return decision, obs, indices, [projected[key] for key in keys]


def finish(engine, rosters, policies, lineups, rng):
    clocks = Counter()

    def choose(seat, decision, view):
        policy = policies[seat]
        if decision.phase == PREVIEW:
            if isinstance(policy, LearnedCourse):
                policy.local.observe(decision)
                policy.channel.receive(decision, seat, view["search"])
            else:
                policy.observe(decision)
            return decision.validate(lineups[seat])
        left = min(DECISION_LIMIT[BATTLE], BATTLE_BANK - clocks[seat])
        current = replace(decision, seconds_left=left, bank_seconds_left=BATTLE_BANK - clocks[seat])
        started = perf_counter()
        action = (policy.choose_with_public_history(current, seat, view["search"])
                  if isinstance(policy, LearnedCourse) else policy(current))
        elapsed = perf_counter() - started
        if elapsed >= left:
            raise TimeoutError("A Showdown label exceeded the Battle clock")
        clocks[seat] += elapsed
        return current.validate(action)

    winner = play_battle(engine, rosters, policies, 0, rng, choose)
    for policy in policies.values():
        if isinstance(policy, LearnedCourse) and policy.metrics["moving_fallback"]:
            raise RuntimeError("A label did not use the recorded PPO executor")
    return winner


def collect(roots, cards, args):
    torch.set_num_threads(1)
    indexed = {ident(card["species"]): card for card in cards}
    profiles = load_card_profiles(cards, with_sets=True)
    package, rl, _ = native(args.source, args.runtime)
    space = package.ActionSpace("gen9vgc")
    allowed = shared_actions(space)
    menu = LineupMenu(space, allowed)
    anchor, alternate = [load_policy(path, allowed, "cpu") for path in (ANCHOR, ALTERNATE)]
    if any(model.action_context is not None or cfg.get("typing", "legacy") != "legacy"
           or cfg.get("rosters", "legacy") != "legacy" for model, cfg in (anchor, alternate)):
        raise ValueError("The label panel requires the deployed public observation")

    def learned(model):
        return LearnedCourse(rl, model, allowed, indexed, profiles, "cpu", "legacy")

    samples = {}
    with Showdown() as engine:
        for root in roots:
            started = perf_counter()
            seat, foe = SEATS if root % 2 == 0 else SEATS[::-1]
            pool, first, _ = sample_game(cards, root)
            draft = JointPolicy(profiles)
            rosters = _draft(pool, first, lambda who, decision: draft(decision) if who == seat or root % 4 < 2
                             else heuristic(decision))
            initial = engine.call("start", format=FORMAT, seed=[30, 11, 28, 26], rosters=rosters,
                                  proxy_seats=list(SEATS), search_seats=list(SEATS), proposal_seats=list(SEATS))
            views = {view["seat"]: view for view in initial["views"]}
            decision, obs, indices, actions = menu_for(views[seat], indexed, rl, allowed, space, menu, anchor[0])
            opposing, _, _, choices = menu_for(views[foe], indexed, rl, allowed, space, menu, alternate[0])
            opposing_joint = JointPolicy(profiles)(opposing)
            distinct = next(action for action in choices if action["leads"] != opposing_joint["leads"])
            seeds = independent_draws(decision, "showdown-full-preview-panel-v1", 2)
            scores = np.zeros((len(EXECUTORS), len(seeds), len(actions)), dtype=np.float32)
            for world, (seed, rival_lineup) in enumerate(zip(seeds, (opposing_joint, distinct), strict=True)):
                for index, action in enumerate(actions):
                    for teacher, name in enumerate(EXECUTORS):
                        rival = learned(alternate[0]) if world else JointPolicy(profiles)
                        ours = learned(anchor[0]) if name == "ppo" else JointPolicy(profiles)
                        winner = finish(engine, rosters, {seat: ours, foe: rival}, {seat: action, foe: rival_lineup}, seed)
                        scores[teacher, world, index] = .5 if winner is None else float(winner == seat)
            path = args.output / "samples" / f"{root}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.savez_compressed(stream, obs=obs, menu=indices, terminal=scores)
            samples[str(root)] = digest(path)
            save(path.with_suffix(".json"), {"seat": seat, "draft": {s: [c["card_id"] for c in rosters[s]] for s in SEATS},
                 "lineups": actions, "opposition": [opposing_joint, distinct], "seeds": seeds,
                 "terminal": scores.tolist(), "seconds": perf_counter() - started})
            print(f"Completed full menu {root}", flush=True)
    return samples


def run(args):
    if args.output.exists() or min(args.train, args.held, args.workers) < 1:
        raise ValueError("Use a new output directory and positive split sizes")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.train + args.held))
    pools = pools_for(cards, roots)
    if any(not used_pools(cards, path).isdisjoint(pools.values()) for path in (Path("."), *args.prior_workspace)):
        raise ValueError("A full-menu panel must use new development pools")
    helpers = Path(__file__).parent
    files = (Path(__file__), ANCHOR, ALTERNATE, *(p.parent / "config.json" for p in (ANCHOR, ALTERNATE)),
             *(helpers / name for name in ("pikapro_paired_lineups.py", "pikapro_matches.py", "pikapro_entities.py",
                                           "pikapro_league.py", "pikapro_portable.py")),
             *(helpers.parent / name for name in ("showdown.cjs", "game.py", "sim.py", "joint.py", "preview85.py")),
             Path("package-lock.json"), CATALOG)
    locked = {str(path): digest(path) for path in files}
    folded = {"train": roots[:args.train], "held": roots[args.train:]}
    save(args.output / "registration.json", {"pools": pools, "split": {
         name: {str(root): pools[str(root)] for root in group} for name, group in folded.items()},
         "inputs": locked, "core_menu": CORE_MENU, "executors": EXECUTORS,
         "wheel_sha256": wheel(args.source, machine_key())["sha256"], "api_attempts": 0})
    samples = {}
    start = perf_counter()
    for batch in parallel(collect, roots, args.workers, cards, args):
        samples.update(batch)
    if samples.keys() != pools.keys() or locked != {str(path): digest(path) for path in files}:
        raise RuntimeError("Collected labels are incomplete or their source changed")
    save(args.output / "report.json", {"pools": pools, "sample_sha256": samples, "wall_seconds": perf_counter() - start,
         "continuations": len(roots) * len(EXECUTORS) * 2 * 12, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("seed", "train", "held", "workers"):
        parser.add_argument(f"--{name}", required=True, type=int)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    run(parser.parse_args())
