"""Fine-tune a previously distilled policy against a fixed league of course policies."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..draft_league import read, save
from .pikapro_entities import ENTITY_MODELS, entity_model
from .pikapro_imitation import native_runtime
from .pikapro_selfplay import PolicyValue, masked, optimize, shared_actions, simulation


def load_policy(path, allowed, device, extra_blocks=0):
    config = read(path.parent / "config.json")
    if config["action_indices"] != allowed.tolist() or config.get("rosters", "legacy") != "legacy":
        raise ValueError(f"Expected a compatible course checkpoint: {path}")
    network = config["network"]
    weights = torch.load(path, map_location="cpu", weights_only=True)
    architecture = config.get("architecture")
    factory = entity_model(architecture) if architecture in ENTITY_MODELS else PolicyValue
    if extra_blocks:
        if architecture in ENTITY_MODELS:
            raise ValueError("Identity block expansion is available for the flat policy")
        # Initialize appended residuals to the identity so capacity comparisons
        # start from the same policy rather than a differently initialized actor.
        network = network | {"blocks": network["blocks"] + extra_blocks}
    model = factory(**network)
    if extra_blocks:
        first_new = len(model.blocks) - extra_blocks
        for index in range(first_new, len(model.blocks)):
            layer = model.blocks[index][-1]
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        defaults = model.state_dict()
        defaults = {k: v for k, v in defaults.items()
                    if k.startswith("blocks.") and int(k.split(".")[1]) >= first_new}
        config = config | {"network": network, "num_parameters": sum(p.numel() for p in model.parameters())}
        weights = weights | defaults
    model.load_state_dict(weights)
    model = model.to(device)
    return model, config


def infer(model, obs):
    if model.action_context is not None:
        # The starting imitation checkpoint was trained with the token inputs masked.
        zeros = obs.new_zeros((*obs.shape[:-1], 12))
        obs = torch.cat((obs, zeros), dim=-1)
    logits, value = model(obs)
    return obs, logits, value


def legal_view(step, rows, sides, allowed, device):
    obs = torch.from_numpy(step.obs[rows, sides]).to(device)
    masks = step.masks[rows, sides][:, allowed]
    acting = step.needs_action[rows, sides]
    if not np.array_equal(masks.any(-1), acting):
        raise RuntimeError("A pending seat is missing a legal non-Tera action")
    masks[:, 0] |= ~acting
    return obs, torch.from_numpy(masks).to(device), acting


def choose(step, model, rivals, rows, sides, roles, allowed, device, sample=False):
    obs, legal, acting = legal_view(step, rows, sides, allowed, device)
    obs, logits, value = infer(model, obs)
    probs = masked(logits, legal).log_softmax(-1)
    action = torch.multinomial(probs.exp(), 1).squeeze(-1) if sample else probs.argmax(-1)
    logp = probs.gather(-1, action[:, None]).squeeze(-1)
    actions = np.full((len(rows), 2), -1, dtype=np.int64)
    actions[rows, sides] = np.where(acting, allowed[action.cpu().numpy()], -1)
    for idx, rival in enumerate(rivals):
        members = rows[roles == idx]
        other = 1 - sides[members]
        obs_foe, legal_foe, acting_foe = legal_view(step, members, other, allowed, device)
        _, reply, _ = infer(rival, obs_foe)
        order = masked(reply, legal_foe).argmax(-1).cpu().numpy()
        actions[members, other] = np.where(acting_foe, allowed[order], -1)
    return actions, (obs, legal, acting, action, logp, value)


def advancing_episode(step, count):
    episode = step.episode.astype(np.int64)
    return episode % 2, (episode // 2) % count


@torch.no_grad()
def collect(env, step, model, rivals, allowed, device, horizon):
    rows = np.arange(len(step.episode))
    history = {key: [] for key in ("obs", "legal", "acting", "actions", "logp", "value", "reward", "done")}
    tally = np.zeros((len(rivals), 4), dtype=np.int64)
    for _ in range(horizon):
        sides, roles = advancing_episode(step, len(rivals))
        choices, (obs, legal, acting, action, logp, value) = choose(
            step, model, rivals, rows, sides, roles, allowed, device, sample=True)
        step = env.step(choices)
        done = step.done.copy()
        outcomes = step.terminated & (step.winner == sides)
        for idx in range(len(rivals)):
            selected = roles == idx
            tally[idx] += [np.count_nonzero(selected & step.terminated), np.count_nonzero(selected & outcomes),
                           np.count_nonzero(selected & step.truncated), np.count_nonzero(selected & acting)]
        reward = torch.from_numpy(step.reward[rows, sides]).to(device)
        for key, data in zip(history, (obs, legal, torch.from_numpy(acting).to(device), action, logp, value,
                                       reward, torch.from_numpy(done).to(device)), strict=True):
            history[key].append(data)
    memory = {name: torch.stack(tensors) for name, tensors in history.items()}
    current_seats, _ = advancing_episode(step, len(rivals))
    last = torch.from_numpy(step.obs[rows, current_seats]).to(device)
    _, _, future = infer(model, last)
    advantage = torch.zeros_like(memory["value"])
    running = torch.zeros_like(future)
    for i in reversed(range(horizon)):
        alive = ~memory["done"][i]
        value = memory["value"][i]
        difference = memory["reward"][i] + .997 * future * alive - value
        running = difference + .997 * .95 * alive * running
        advantage[i] = running
        future = value
    active = advantage[memory["acting"]]
    memory["return"] = memory.pop("value") + advantage
    memory["advantage"] = (advantage - active.mean()) / active.std().clamp_min(1e-5)
    for key in ("reward", "done"):
        del memory[key]
    return step, {key: tensor.flatten(0, 1) for key, tensor in memory.items()}, tally


@torch.no_grad()
def held(agent, rivals, rl, teams, allowed, device, threads, seed):
    count = len(teams)
    env = simulation(rl, threads, teams + [pair[::-1] for pair in teams], 2 * count, seed)
    rows = np.arange(2 * count)
    seats = (rows >= count).astype(np.int64)
    roles = np.zeros_like(rows)
    reports = []
    for rival in rivals:
        step = env.reset(seed=seed)
        terminal = np.zeros(len(rows), bool)
        wins = np.zeros(len(rows), bool)
        truncated = decisive = 0
        for _ in range(175):
            orders, _ = choose(step, agent, [rival], rows, seats, roles, allowed, device)
            step = env.step(orders)
            ended = step.done & ~terminal
            wins[ended] = step.terminated[ended] & (step.winner[ended] == seats[ended])
            decisive += int(np.count_nonzero(ended & step.terminated))
            truncated += int(np.count_nonzero(ended & step.truncated))
            terminal |= ended
            if terminal.all():
                break
        if not terminal.all():
            raise RuntimeError("Held native matches are missing recorded outcomes")
        reports.append(dict(wins=int(wins.sum()), games=len(rows), terminated=decisive, truncated=truncated,
                            pair_wins=(wins[:count].astype(int) + wins[count:]).tolist()))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "runtime", "teams", "anchor", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--rivals", nargs="+", type=Path, required=True)
    for key, value in dict(seed=26573301, batch=768, horizon=16, updates=180, minibatch=1024, threads=8).items():
        parser.add_argument(f"--{key}", type=int, default=value)
    parser.add_argument("--extra-blocks", type=int, default=0)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--save-update", type=int, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or args.extra_blocks < 0 or min(args.batch, args.horizon, args.updates, args.minibatch, args.threads) < 2:
        parser.error("Use fresh output and valid positive training counts")
    _, rl = native_runtime(args)
    registration = read(args.teams / "registration.json")
    teams_path = args.teams / "teams.json"
    if sha256(teams_path.read_bytes()).hexdigest() != registration["teams_sha256"]:
        raise ValueError("The registered teams file changed")
    teams = read(teams_path)
    train_count = len(teams["train"])
    if args.train_limit is not None:
        if not 2 <= args.train_limit <= train_count:
            parser.error("Train limit must fit the registered team population")
        train_count = args.train_limit
    retained = {0, args.updates // 2, args.updates, *args.save_update}
    if not all(0 <= update <= args.updates for update in retained):
        parser.error("Saved updates must be inside the training run")
    # Pair orientation/league membership progress independently of the team index.
    if np.gcd(train_count, 2 * len(args.rivals)) != 1:
        raise ValueError("Use training teams coprime to the number of seat and rival assignments")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    env = simulation(rl, args.threads, teams["train"][:train_count], args.batch, args.seed)
    allowed = shared_actions(env.space)
    model, config = load_policy(args.anchor, allowed, device, args.extra_blocks)
    if config.get("typing") not in ("legacy", "masked") or (config.get("typing") == "legacy" and model.action_context is not None):
        raise ValueError("The training anchor must use the native public observation without live action tokens")
    rivals = [load_policy(path, allowed, device)[0].eval() for path in args.rivals]
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, eps=1e-5)
    source = (Path(__file__), *[Path(__file__).with_name(name) for name in
                               ("pikapro_selfplay.py", "pikapro_imitation.py", "pikapro_parity.py", "pikapro_entities.py")])
    locked = {str(path): sha256(path.read_bytes()).hexdigest() for path in (
        *source, args.anchor, *args.rivals, *(p.parent / "config.json" for p in [args.anchor, *args.rivals]),
        teams_path, args.teams / "registration.json")}
    save(args.output / "config.json", config | {"method": "fixed-opponent league PPO from a registered supervised policy",
         "training_population": train_count, "retained_updates": sorted(retained),
         "training_pool_subset": "first training_population teams in the locked registration",
         "training_args": {key: ([str(p) for p in value] if isinstance(value, list) else str(value))
                           for key, value in vars(args).items()},
         "locked": locked, "torch": torch.__version__, "api_attempts": 0})
    torch.manual_seed(args.seed)
    step = env.reset(seed=args.seed)
    total = np.zeros((len(rivals), 4), dtype=np.int64)
    started, curves = perf_counter(), []
    for update in range(args.updates + 1):
        row = {"update": update}
        if update:
            before = perf_counter()
            step, memory, tally = collect(env, step, model, rivals, allowed, device, args.horizon)
            row["rollout_seconds"] = perf_counter() - before
            total += tally
            before = perf_counter()
            row.update(optimize(model, optimizer, memory, args.minibatch, 2, device))
            row["optimization_seconds"] = perf_counter() - before
        if update in retained:
            row["held"] = held(model, rivals, rl, teams["held"], allowed, device, args.threads, args.seed + 1)
            torch.save(model.state_dict(), args.output / f"update-{update}.pt")
        row.update(elapsed_seconds=perf_counter() - started, league_totals=total.tolist())
        curves.append(row)
        save(args.output / "updates" / f"{update:04}.json", row)
        if "held" in row or update % 15 == 0:
            print({key: value for key, value in row.items() if key != "held"} |
                  {"held_wins": [match["wins"] for match in row.get("held", ())]}, flush=True)
    if {name: sha256(Path(name).read_bytes()).hexdigest() for name in locked} != locked:
        raise RuntimeError("League inputs changed during training")
    save(args.output / "training.json", {"curves": curves, "league_total_columns": [
         "completed", "wins", "truncated", "learner_decisions"], "api_cost_usd": 0.,
         "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)})


if __name__ == "__main__":
    main()
