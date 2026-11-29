"""Batch frozen-policy inference across native Preview continuation branches."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .pikapro_league import infer
from .pikapro_selfplay import masked


@torch.inference_mode()
def simulate_menu(grid, orders, deadline):
    """Keep each candidate's initial RNG identical to the serial reference."""
    if not orders:
        raise ValueError("The menu must contain at least one lineup")
    device = grid.search.device
    runners = [grid.env, *(grid.search.rl.VecEnv(**grid.env.config) for _ in orders[1:])]
    actions = np.full((len(orders), len(grid.rows), 2), -1, dtype=np.int64)
    actions[:, grid.rows, grid.sides] = np.asarray(orders)[:, None]
    actions[:, grid.rows, 1 - grid.sides] = grid.foes
    result = np.full(actions.shape[:2], np.nan)
    finished = np.zeros(actions.shape[:2], dtype=bool)
    live = {}
    for i, runner in enumerate(runners):
        if perf_counter() >= deadline:
            raise TimeoutError("Batched Preview search budget elapsed")
        start = runner.reset(seed=grid.seed)
        if not start.masks[grid.rows[:, None], np.arange(2), actions[i]].all():
            raise ValueError("A batched Preview order is illegal")
        live[i] = runner.step(actions[i])

    for _ in range(256):
        for i, step in list(live.items()):
            terminal = step.terminated & ~finished[i]
            result[i, terminal] = np.where(step.winner[terminal] < 0, .5,
                                           step.winner[terminal] == grid.sides[terminal])
            finished[i] |= step.done
            if finished[i].all():
                del live[i]
        if not live:
            return result
        if perf_counter() >= deadline:
            raise TimeoutError("Batched Preview search budget elapsed")
        actions.fill(-1)
        for models, assignments, sides in (
            (grid.search.own, grid.roles % 2, grid.sides),
            (grid.search.rivals, grid.roles // 2, 1 - grid.sides),
        ):
            for i, model in enumerate(models):
                jobs = []
                observations = []
                legal = []
                for lane, step in live.items():
                    rows = grid.rows[(assignments == i) & step.needs_action[grid.rows, sides]]
                    if not len(rows):
                        continue
                    seats = sides[rows]
                    jobs.append((lane, rows, seats))
                    observations.append(step.obs[rows, seats])
                    legal.append(step.masks[rows, seats][:, grid.search.allowed])
                if not jobs:
                    continue
                legal = np.concatenate(legal)
                if not legal.any(1).all():
                    raise ValueError("A batched continuation is missing a legal course choice")
                mask = torch.as_tensor(legal, device=device)
                raw = torch.as_tensor(np.concatenate(observations), device=device)
                _, scores, _ = infer(model, raw)
                if not torch.isfinite(scores[mask]).all():
                    raise ValueError("Nonfinite legal continuation score")
                choices = grid.search.allowed[masked(scores, mask).argmax(-1).cpu().numpy()]
                offset = 0
                for lane, rows, seats in jobs:
                    actions[lane, rows, seats] = choices[offset:offset + len(rows)]
                    offset += len(rows)
        live = {i: runners[i].step(actions[i]) for i in live}
    raise RuntimeError("The batched terminal Preview simulation did not finish")


def benchmark(args):
    from ..combination_preview import preview_snapshot
    from ..draft_leaf import CATALOG
    from ..draft_league import read, save
    from ..lineup import index_cards
    from ..planning_preview import diverse_deployments, publish_sets
    from ..preview85 import reverse_view
    from ..sim import SEATS, Showdown
    from ..tactics import tactical_actions
    from .native_preview_search import NativePreviewReview, RolloutGrid, lineup_order, lock

    if args.output.exists() or args.cases < 1 or len(args.device) != len(set(args.device)):
        raise ValueError("Choose fresh output, positive cases and distinct devices")
    torch.set_num_threads(1)
    cards = read(CATALOG)
    indexed = index_cards(cards)
    by_id = {card["card_id"]: card for card in cards}
    decompositions = read(args.reference)["records"]["frozen"]
    examples = [(root, rival, game) for root, names in sorted(decompositions.items())
                for rival, cases in sorted(names.items()) for game in cases][:args.cases]
    if len(examples) != args.cases:
        raise ValueError("The development reference does not have enough games")
    comparison = {}
    terminals = {}
    for device in args.device:
        review = NativePreviewReview(args.source, args.runtime, indexed, device)
        case_reports = []
        with Showdown() as engine:
            for i, (root, rival, game) in enumerate(examples):
                rosters = {s: [by_id[c] for c in game["roster"][s]] for s in SEATS}
                seat = game["actor"]
                decision = preview_snapshot(rosters, game["battle_seed"], engine)[seat]
                board = publish_sets(decision.observation, indexed)
                species = [tuple(mon["species"] for mon in board[key]) for key in ("team", "opponent_team")]
                a_rank = tactical_actions(decision)
                b_rank = tactical_actions(reverse_view(decision, indexed))
                moves = diverse_deployments(a_rank, game["lineups"][seat], 10)
                hypotheses = diverse_deployments(b_rank, b_rank[0], 4)
                teams = [review.pack(group) for group in species]
                orders, opposite = [
                    [review.orders[lineup_order(action, {name: j for j, name in enumerate(group)})]
                     for action in actions]
                    for group, actions in zip(species, (moves, hypotheses), strict=True)
                ]
                grid = RolloutGrid(review, teams, opposite, 1, 0, 487197 + i)
                before = perf_counter()
                serial = np.stack([grid(order, before + 60.) for order in orders])
                began = perf_counter()
                batch = simulate_menu(grid, orders, began + 60.)
                done = perf_counter()
                name = f"{root}/{rival}/{seat}"
                terminals.setdefault(name, {})[device] = batch
                case_reports.append({"case": name, "simulated": int(batch.size),
                                     "terminal": int(np.isfinite(batch).sum()),
                                     "identical_terminal_results": bool(np.array_equal(serial, batch, equal_nan=True)),
                                     "serial_seconds": began - before, "batch_seconds": done - began})
                print(device, case_reports[-1], flush=True)
        comparison[device] = case_reports
    common = {name: all(np.array_equal(values[args.device[0]], value, equal_nan=True) for value in values.values())
              for name, values in terminals.items()}
    save(args.output, {"reference": {str(args.reference): sha256(args.reference.read_bytes()).hexdigest()},
          "setup": lock(args.source), "serial_batch": comparison, "batched_device_agreement": common, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), action="append", required=True)
    parser.add_argument("--cases", type=int, default=4)
    benchmark(parser.parse_args())
