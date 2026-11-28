"""Capture complete offline matches for a public opponent-reply training experiment."""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .. import sim
from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import parallel, pools_for, read, save
from ..game import BATTLE, PREVIEW
from . import champions_lab_opponent, external_controls
from .terminal_gate_audit import digest


def traces(roots, cards, args):
    records = []
    play_battle, play_game = sim.play_battle, sim.play_game

    def capture(engine, catalog, policies, root, clocks):
        opponent = next(iter(policies))
        actor = next(seat for seat in sim.SEATS if seat != opponent)

        def route(simulator, rosters, participants, seed, battle_seed, choose):
            lineups, trace = {}, []

            def selected(seat, decision, view):
                action = choose(seat, decision, view)
                if action is not None:
                    if decision.phase == PREVIEW:
                        lineups[seat] = action
                    elif decision.phase == BATTLE:
                        trace.append({"seat": seat, "turn": decision.observation["turn"], "action": action})
                return action

            winner = play_battle(simulator, rosters, participants, seed, battle_seed, selected)
            records.append({"root": root, "actor": actor, "opponent": args.opponent, "winner": winner,
                            "battle_seed": battle_seed, "lineups": lineups, "trace": trace,
                            "roster": {seat: [card["card_id"] for card in team] for seat, team in rosters.items()}})
            if set(lineups) != set(sim.SEATS) or {row["seat"] for row in trace} != set(sim.SEATS):
                raise RuntimeError("A source game did not cover all stages on both sides")
            return winner

        with patch.object(sim, "play_battle", route):
            return play_game(engine, catalog, policies, root, clocks)

    started = perf_counter()
    with patch.object(external_controls, "play_game", capture):
        controls = external_controls.evaluate(args, cards, roots)
    names = args.controls
    groups = {(root, seat): 0 for root in roots for seat in sim.SEATS}
    for record in records:
        key = (record["root"], record["actor"])
        count = groups[key]
        record["control"] = names[count]
        pair = controls[record["root"]][names[count]]
        reference = next(game for game in pair if game["actor"] != record["actor"])
        if record["winner"] != reference["winner"]:
            raise RuntimeError("A traced game differs from the completed source match")
        groups[key] += 1
    if any(count != len(names) for count in groups.values()):
        raise RuntimeError("An external policy did not fill both seats and controls")
    path = args.output / f"traces-{roots[0]}.json"
    save(path, records)
    return path.name, digest(path), len(records), perf_counter() - started


def snapshot(args):
    files = [Path(__file__), Path(external_controls.__file__), Path(sim.__file__),
             Path(sim.__file__).with_name("showdown.cjs"), CATALOG]
    return {"code": {str(path): digest(path) for path in files}, "rival": external_controls.source_lock(args)}


def run(args):
    if args.output.exists() or min(args.pools, args.workers) < 1 or not 0 <= args.validation < args.pools:
        raise ValueError("Use a fresh collection and positive pools and workers")
    if args.fold == "held" and args.validation:
        raise ValueError("Held rival trajectories cannot contain a training split")
    args.controls = ["joint", "tactical"]
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pools))
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != len(pools) or any(not used_pools(cards, folder).isdisjoint(pools.values())
                                                   for folder in (Path("."), *args.prior_workspace)):
        raise ValueError("Use novel training or held card pools")
    frozen = snapshot(args)
    save(args.output / "registration.json", {"pools": pools, "source": frozen, "opponent": args.opponent,
         "validation_roots": roots[-args.validation:] if args.validation else [], "fold": args.fold,
         "controls": args.controls, "api_attempts": 0})
    results, total = {}, 0
    started = perf_counter()
    for name, sha, games, seconds in parallel(traces, roots, args.workers, cards, args):
        results[name] = {"sha256": sha, "games": games, "seconds": seconds}
        total += games
        print(args.opponent, "recorded", total, "full games", flush=True)
    if total != 4 * len(pools) or snapshot(args) != frozen:
        raise RuntimeError("The trajectory input changed or coverage was incomplete")
    save(args.output / "completed.json", {"pools": pools, "api_attempts": 0, "files": results,
         "full_games": total, "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponent", choices=(champions_lab_opponent.SEARCH, external_controls.ABRA,
                        external_controls.EZPE, external_controls.VGC_BENCH), required=True)
    for name in ("source", "runtime", "parser-source", "parser-runtime", "quicksilver", "ace-trainer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=name in ("source", "ace-trainer", "output"))
    for name in ("seed", "pools", "workers"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--validation", type=int, default=0)
    parser.add_argument("--fold", choices=("train", "held"), required=True)
    parser.add_argument("--prior-workspace", action="append", type=Path, default=[])
    run(parser.parse_args())
