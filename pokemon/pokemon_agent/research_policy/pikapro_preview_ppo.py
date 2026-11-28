"""Train a lineup policy on terminal outcomes under a frozen Battle executor."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_league import read, save
from .pikapro_imitation import native_runtime
from .pikapro_league import choose, load_policy
from .pikapro_parity import WHEEL
from .pikapro_selfplay import optimize, shared_actions, simulation


@torch.no_grad()
def terminal_batch(env, seed, preview, battle, rivals, allowed, device, sample):
    step = env.reset(seed=seed)
    rows = np.arange(len(step.episode))
    sides = rows % 2
    roles = (rows // 2) % len(rivals)
    if not step.needs_action.all() or np.any(step.masks[..., :env.space.joint_size]):
        raise RuntimeError("Terminal lineup training must start at shared Team Preview")
    choices, (obs, legal, _, action, logp, value) = choose(
        step, preview, rivals, rows, sides, roles, allowed, device, sample=sample)
    step = env.step(choices)
    finished = np.zeros(len(rows), dtype=bool)
    terminal = np.zeros_like(finished)
    payoff = np.zeros(len(rows), dtype=np.float32)
    continuation_decisions = 0
    for _ in range(256):
        ended = step.done & ~finished
        scored = ended & step.terminated
        payoff[scored] = np.where(step.winner[scored] < 0, 0.,
                                  np.where(step.winner[scored] == sides[scored], 1., -1.))
        terminal |= scored
        finished |= ended
        if finished.all():
            break
        continuation_decisions += int(np.count_nonzero(step.needs_action[rows, sides] & ~finished))
        orders, _ = choose(step, battle, rivals, rows, sides, roles, allowed, device)
        step = env.step(orders)
    if not finished.all():
        raise RuntimeError("Some lineup samples did not reach the simulator's terminal or turn cap")

    tally = []
    for idx in range(len(rivals)):
        group = roles == idx
        tally.append([int(np.count_nonzero(group & terminal & (payoff == 1))),
                      int(np.count_nonzero(group & terminal & (payoff == -1))),
                      int(np.count_nonzero(group & terminal & (payoff == 0))),
                      int(np.count_nonzero(group & ~terminal))])
    stats = {"by_rival": tally, "learner_continuation_decisions": continuation_decisions}
    keep = torch.as_tensor(terminal, device=device)
    target = torch.as_tensor(payoff, device=device)[keep]
    if len(target) < 2:
        raise RuntimeError("Too few scored lineup samples")
    advantage = target - value[keep]
    memory = {"obs": obs[keep], "legal": legal[keep], "actions": action[keep], "logp": logp[keep],
              "return": target, "acting": torch.ones_like(target, dtype=torch.bool),
              "advantage": (advantage - advantage.mean()) / advantage.std().clamp_min(1e-5)}
    return memory, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "teams", "anchor", "battle", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--rivals", required=True, nargs="+", type=Path)
    for name, default in (("seed", 621472), ("batch", 576), ("updates", 180), ("threads", 6)):
        parser.add_argument(f"--{name}", default=default, type=int)
    args = parser.parse_args()
    if (args.output.exists() or args.updates < 2 or args.threads < 1
            or args.batch < 2 * len(args.rivals) or args.batch % (2 * len(args.rivals))):
        parser.error("Use a fresh destination and a batch with equal assignments to rival and seat")
    _, rl = native_runtime(args)
    registration = args.teams / "registration.json"
    teams_path = args.teams / "teams.json"
    if sha256(teams_path.read_bytes()).hexdigest() != read(registration)["teams_sha256"]:
        raise ValueError("Registered training teams changed")
    teams = read(teams_path)
    rng = np.random.default_rng(args.seed)
    if args.batch > len(teams["train"]):
        parser.error("One batch cannot exceed the number of registered train pairs")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    probe = simulation(rl, args.threads, teams["train"][:2], 2, args.seed)
    allowed = shared_actions(probe.space)
    del probe
    model, config = load_policy(args.anchor, allowed, device)
    battle, battle_config = load_policy(args.battle, allowed, device)
    loaded_rivals = [load_policy(path, allowed, device) for path in args.rivals]
    if any(meta.get("typing", "legacy") not in ("legacy", "masked")
           or (meta.get("typing", "legacy") == "legacy" and net.action_context is not None)
           for net, meta in ((model, config), (battle, battle_config), *loaded_rivals)):
        raise ValueError("Preview-only training expects native observations without extra live action tokens")
    rivals = [net.eval() for net, _ in loaded_rivals]
    battle.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, eps=1e-5)
    paths = [Path(__file__), registration, teams_path, args.anchor, args.battle, *args.rivals]
    paths.extend(path.parent / "config.json" for path in (args.anchor, args.battle, *args.rivals))
    paths.extend(Path(__file__).with_name(name) for name in (
        "pikapro_league.py", "pikapro_selfplay.py", "pikapro_imitation.py", "pikapro_parity.py", "pikapro_entities.py"))
    locked = {str(path): sha256(path.read_bytes()).hexdigest() for path in paths}
    retained = {0, args.updates // 2, args.updates}
    save(args.output / "config.json", config | {"method": "Preview-only terminal outcome PPO with fixed Battle",
         "provenance": locked, "retained_updates": sorted(retained), "wheel_sha256": WHEEL, "api_attempts": 0,
         "training_args": {key: [str(p) for p in value] if isinstance(value, list) else str(value)
                           for key, value in vars(args).items()}})
    held_teams = [pair for pair in teams["held"] for _ in range(2 * len(rivals))]
    held = simulation(rl, args.threads, held_teams, len(held_teams), args.seed + 1)
    torch.manual_seed(args.seed)
    curves, started = [], perf_counter()
    for update in range(args.updates + 1):
        row = {"update": update}
        if update:
            batch_ids = rng.choice(len(teams["train"]), args.batch, replace=False).tolist()
            seed = int(rng.integers(1, 2**32))
            env = simulation(rl, args.threads, [teams["train"][i] for i in batch_ids], args.batch, seed)
            before = perf_counter()
            memory, tally = terminal_batch(env, seed, model, battle, rivals, allowed, device, sample=True)
            del env
            row.update(tally, rollout_seconds=perf_counter() - before)
            row.update(optimize(model, optimizer, memory, 384, 2, device))
        if update in retained:
            _, row["held"] = terminal_batch(held, args.seed + 1, model, battle, rivals, allowed, device, sample=False)
            torch.save(model.state_dict(), args.output / f"update-{update}.pt")
        row["elapsed_seconds"] = perf_counter() - started
        curves.append(row)
        save(args.output / "updates" / f"{update:04}.json", row)
        if update in retained or update % 20 == 0:
            print(row, flush=True)
    if any(sha256(Path(name).read_bytes()).hexdigest() != digest for name, digest in locked.items()):
        raise RuntimeError("The Preview-only training inputs changed")
    save(args.output / "training.json", {"curves": curves, "by_rival_columns": ["win", "loss", "draw", "truncated"],
         "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device), "api_cost_usd": 0.})


if __name__ == "__main__":
    main()
