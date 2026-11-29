"""Train a masked policy/value network on course teams with vectorized Battle self-play."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..blind85 import used_pools
from ..draft_last_pick import sample_game
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import ident
from ..policy import heuristic
from ..sim import _draft, fingerprint
from ..tactics import tactical
from .pikapro_parity import UPSTREAM, WHEEL, pack_teams


class PolicyValue(nn.Module):
    def __init__(self, inputs, actions, width, blocks, card_vocab=0, action_vocab=0):
        super().__init__()
        self.cards = nn.Embedding(card_vocab, 24) if card_vocab else None
        self.action_tokens = nn.Embedding(action_vocab, 24, padding_idx=0) if action_vocab else None
        self.action_context = nn.Linear(12 * 24, width, bias=False) if action_vocab else None
        if self.action_context is not None:
            nn.init.zeros_(self.action_context.weight)
        self.encode = nn.Linear(inputs + (12 * 23 if self.cards is not None else 0), width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                                 nn.GELU(), nn.Linear(width, width)) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        self.policy = nn.Linear(width, actions)
        self.value = nn.Linear(width, 1)
        self.policy.weight.data.mul_(.04)
        self.policy.bias.data.zero_()
        self.value.bias.data.zero_()

    def forward(self, observation):
        if self.action_context is not None:
            tokens = self.action_tokens(observation[..., -12:].long()).flatten(-2)
            observation = observation[..., :-12]
        if self.cards is not None:
            roster = self.cards(observation[..., -12:].long()).flatten(-2)
            observation = torch.cat((observation[..., :-12], roster), dim=-1)
        x = self.encode(observation)
        if self.action_context is not None:
            x = x + self.action_context(tokens)
        for block in self.blocks:
            x = x + block(x)
        x = self.norm(x)
        return self.policy(x), self.value(x).squeeze(-1)


def shared_actions(space):
    """Course Showdown has no Tera orders, even when the native format does."""
    slots = [index for index in range(space.slot_size)
             if not space.decode_slot(index).gimmick]
    return np.array([space.joint_index([a, b]) for a in slots for b in slots] +
                    list(range(space.joint_size, space.size)), dtype=np.int64)


def catalog_ids(cards):
    return {ident(card["species"]): i for i, card in enumerate(sorted(cards, key=lambda card: card["card_id"]), 1)}


def public_ids(index, own, foe, mode):
    if mode == "masked":
        return [0] * 12
    return [*sorted(index[ident(name)] for name in own), *sorted(index[ident(name)] for name in foe)]


class PublicRosters:
    """Attach the public pre-Preview six on each side. Never include the selected four."""

    def __init__(self, engine, teams, index, mode):
        self.engine = engine
        self.space = engine.space
        rows = []
        for pair in teams:
            names = [[mon.split("|", 2)[1] or mon.split("|", 1)[0] for mon in team.split("]")] for team in pair]
            rows.append([public_ids(index, names[0], names[1], mode), public_ids(index, names[1], names[0], mode)])
        self.public = np.asarray(rows, dtype=np.float32)

    def attach(self, step):
        rosters = self.public[step.episode % len(self.public)]
        return SimpleNamespace(obs=np.concatenate((step.obs, rosters), axis=-1), masks=step.masks,
                               needs_action=step.needs_action, reward=step.reward, terminated=step.terminated,
                               truncated=step.truncated, done=step.done, winner=step.winner)

    def reset(self, *, seed):
        return self.attach(self.engine.reset(seed=seed))

    def step(self, actions):
        return self.attach(self.engine.step(actions))


def simulation(rl, threads, teams, batch, seed, index=None, mode="legacy"):
    env = rl.VecEnv("gen9vgc", n=batch, threads=threads, teams=teams, seed=seed, observation="basic",
                    opponent="external", masks="joint", ots=False, hp="percent", reward="terminal",
                    max_turns=60, autoreset="same_step", side_randomization=False, spin_us=0)
    return env if mode == "legacy" else PublicRosters(env, teams, index, mode)


def inputs(step, allowed, target):
    masks = np.ascontiguousarray(step.masks[..., allowed])
    acting = step.needs_action.copy()
    if not np.array_equal(masks.any(-1), acting):
        raise RuntimeError("The projected legal menu has no usable course action for a pending seat")
    masks[..., 0] |= ~acting
    obs = torch.from_numpy(step.obs).to(target, copy=True)
    legal = torch.from_numpy(masks).to(target)
    return obs, legal, acting


def masked(logits, legal):
    return logits.float().masked_fill(~legal, -1e9)


@torch.no_grad()
def evaluate(model, rl, threads, teams, allowed, device, seed, index, mode):
    # Each matchup is represented twice, with the model in opposite actual seats.
    batch = 2 * len(teams)
    env = simulation(rl, threads, teams + [pair[::-1] for pair in teams], batch, seed, index, mode)
    step = env.reset(seed=seed)
    match = np.arange(batch)
    side = (match >= len(teams)).astype(np.int64)
    opponent = 1 - side
    terminal = np.zeros(batch, bool)
    outcomes = np.zeros(batch, float)
    repeats = Random(seed)
    for _ in range(150):
        obs, legal, acting = inputs(step, allowed, device)
        logits, _ = model(obs[match, side])
        own = masked(logits, legal[match, side]).argmax(-1).cpu().numpy()
        options = step.masks[match, opponent][:, allowed]
        other = np.full(batch, -1, dtype=np.int64)
        for i in match[acting[match, opponent]]:
            other[i] = repeats.choice(np.flatnonzero(options[i]))
        actions = np.full((batch, 2), -1, dtype=np.int64)
        actions[match, side] = allowed[own]
        actions[match, opponent] = np.where(other < 0, -1, allowed[other])
        step = env.step(np.where(acting, actions, -1))
        ended = step.done & ~terminal
        outcomes[ended] = (step.winner[ended] == side[ended]).astype(float)
        terminal |= ended
        if terminal.all():
            break
    return {"wins": int(outcomes.sum()), "completed": int(terminal.sum()), "scheduled": batch,
            "pair_wins": (outcomes[:len(teams)] + outcomes[len(teams):]).astype(int).tolist(),
            "kind": "greedy native Preview/Battle against uniform legal random"}


@torch.no_grad()
def collect(model, env, step, allowed, device, horizon):
    memory = {name: [] for name in ("obs", "legal", "acting", "actions", "logp", "value", "reward", "done")}
    completed = truncated = decisions = 0
    for _ in range(horizon):
        obs, legal, acting = inputs(step, allowed, device)
        logits, value = model(obs)
        logp = masked(logits, legal).log_softmax(-1)
        choice = torch.multinomial(logp.flatten(0, 1).exp(), 1).view_as(value)
        selected = logp.gather(-1, choice[..., None]).squeeze(-1)
        step = env.step(np.where(acting, allowed[choice.cpu().numpy()], -1))
        completed += int(step.terminated.sum())
        truncated += int(step.truncated.sum())
        decisions += int(acting.sum())
        for name, tensor in zip(memory, (obs, legal, torch.from_numpy(acting).to(device), choice, selected, value,
                                         torch.from_numpy(step.reward).to(device, copy=True),
                                         torch.from_numpy(step.done).to(device)), strict=True):
            memory[name].append(tensor)
    memory = {name: torch.stack(tensors) for name, tensors in memory.items()}
    _, future = model(torch.from_numpy(step.obs).to(device))
    advantage = torch.zeros_like(memory["value"])
    running = torch.zeros_like(future)
    for i in reversed(range(horizon)):
        alive = (~memory["done"][i]).unsqueeze(-1)
        current = memory["value"][i]
        difference = memory["reward"][i] + .997 * future * alive - current
        running = difference + .997 * .95 * alive * running
        advantage[i] = running
        future = current
    memory["return"] = memory["value"] + advantage
    active = advantage[memory["acting"]]
    memory["advantage"] = (advantage - active.mean()) / active.std().clamp_min(1e-5)
    used = ("obs", "legal", "acting", "actions", "logp", "return", "advantage")
    return step, {name: memory[name].flatten(0, 2) for name in used}, (completed, truncated, decisions)


def optimize(model, optimizer, memory, minibatch, epochs, device):
    measures = []
    for _ in range(epochs):
        for selected in torch.randperm(len(memory["return"]), device=device).split(minibatch):
            step = {name: values.index_select(0, selected) for name, values in memory.items()}
            logits, value = model(step["obs"])
            logp = masked(logits, step["legal"]).log_softmax(-1)
            chosen = logp.gather(-1, step["actions"][:, None]).squeeze(-1)
            ratio = (chosen - step["logp"]).exp()
            weighted = ratio * step["advantage"]
            limit = ratio.clamp(.8, 1.2) * step["advantage"]
            active = step["acting"].float()
            count = active.sum().clamp_min(1)
            actor = -(torch.minimum(weighted, limit) * active).sum() / count
            entropy = -((logp.exp() * logp).sum(-1) * active).sum() / count
            critic = F.mse_loss(value, step["return"])
            loss = actor + .5 * critic - .012 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .8)
            optimizer.step()
            measures.append(torch.stack((actor.detach(), critic.detach(), entropy.detach())))
    return dict(zip(("policy_loss", "value_mse", "entropy"), torch.stack(measures).mean(0).tolist(), strict=True))


def prepare(args):
    cards = read(CATALOG)
    pools = pools_for(cards, range(args.seed, args.seed + args.train_pools + args.held_pools))
    if len(set(pools.values())) != len(pools) or any(
        not used_pools(cards, workspace).isdisjoint(pools.values())
        for workspace in (Path("."), *args.prior_workspace)
    ):
        raise ValueError("Self-play and development splits must use fresh distinct pools")
    rows = []
    for i, root in enumerate(pools):
        pool, first, _ = sample_game(cards, root)
        rng = Random(f"pikapro-draft/{root}")

        def select(seat, decision):
            if i % 4 == 0 and seat != first:
                return rng.choice(decision.actions)
            return (tactical if (i + (seat == first)) % 2 else heuristic)(decision)

        rows.append(_draft(pool, first, select))
    packed = pack_teams(rows)
    save(args.output / "teams.json", {"train": packed[:args.train_pools], "held": packed[args.train_pools:]})
    save(args.output / "registration.json", {"pools": pools, "train_pools": args.train_pools,
         "held_pools": args.held_pools, "held_usage": "native diagnostic only", "api_attempts": 0,
         "showdown_package_sha256": sha256(Path("package-lock.json").read_bytes()).hexdigest(),
         "teams_sha256": sha256((args.output / "teams.json").read_bytes()).hexdigest()})


def train(args):
    wheel = args.source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl"
    if sha256(wheel.read_bytes()).hexdigest() != WHEEL:
        raise ValueError("Expected the attested 0.2.0 Windows wheel")
    sys.path.insert(0, str(args.runtime.resolve(strict=True)))
    from pikapro import __version__, rl

    if __version__ != "0.2.0" or args.output.exists():
        raise ValueError("Use the pinned runtime and a fresh checkpoint directory")
    registration = read(args.teams / "registration.json")
    teams_path = args.teams / "teams.json"
    if sha256(teams_path.read_bytes()).hexdigest() != registration["teams_sha256"]:
        raise ValueError("The registered teams file changed")
    teams = read(teams_path)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)
    index = catalog_ids(read(CATALOG))
    env = simulation(rl, args.threads, teams["train"], args.batch, args.seed, index, args.rosters)
    step = env.reset(seed=args.seed)
    allowed = shared_actions(env.space)
    config = dict(inputs=step.obs.shape[-1], actions=len(allowed), width=args.width, blocks=args.blocks)
    if args.rosters != "legacy":
        config["card_vocab"] = len(index) + 1
    model = PolicyValue(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, eps=1e-5)
    train_config = {**vars(args), "network": config, "num_parameters": sum(p.numel() for p in model.parameters()),
                    "action_indices": allowed.tolist(), "wheel_sha256": WHEEL, "upstream_commit": UPSTREAM,
                    "catalog_ids_sha256": fingerprint(index) if args.rosters != "legacy" else None,
                    "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                    "probe_sha256": sha256(Path(__file__).with_name("pikapro_parity.py").read_bytes()).hexdigest(),
                    "teams_sha256": registration["teams_sha256"], "torch": torch.__version__}
    save(args.output / "config.json", json.loads(json.dumps(train_config, default=str)))
    start = perf_counter()
    curves = []
    total = np.zeros(3, dtype=np.int64)
    for update in range(args.updates + 1):
        metrics, rollout, optimization = {}, 0., 0.
        if update:
            before = perf_counter()
            step, memory, counts = collect(model, env, step, allowed, device, args.horizon)
            rollout = perf_counter() - before
            total += counts
            before = perf_counter()
            metrics = optimize(model, optimizer, memory, args.minibatch, args.epochs, device)
            optimization = perf_counter() - before
        if update in (0, args.updates // 2, args.updates):
            metrics["held"] = evaluate(model, rl, args.threads, teams["held"], allowed, device, args.seed + 1,
                                       index, args.rosters)
            torch.save(model.state_dict(), args.output / f"update-{update}.pt")
        row = {"update": update, "completed_battles": int(total[0]), "truncated_battles": int(total[1]),
               "player_decisions": int(total[2]), "elapsed_seconds": perf_counter() - start,
               "rollout_seconds": rollout, "optimization_seconds": optimization, **metrics}
        curves.append(row)
        save(args.output / "updates" / f"{update:04}.json", row)
        if "held" in row or update % 10 == 0:
            print({key: value for key, value in row.items() if key != "held"} |
                  ({"held_wins": row["held"]["wins"]} if "held" in row else {}), flush=True)
    save(args.output / "training.json", {"curves": curves, "api_cost_usd": 0.,
         "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    data = modes.add_parser("prepare")
    training = modes.add_parser("train")
    for command in (data, training):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--seed", type=int, required=True)
    data.add_argument("--train-pools", type=int, required=True)
    data.add_argument("--held-pools", type=int, required=True)
    data.add_argument("--prior-workspace", type=Path, action="append", default=[])
    for name in ("teams", "source", "runtime"):
        training.add_argument(f"--{name}", type=Path, required=True)
    for name, default in dict(width=256, blocks=3, batch=256, horizon=16, minibatch=768,
                              epochs=2, updates=80, threads=4).items():
        training.add_argument(f"--{name}", type=int, default=default)
    training.add_argument("--device", default="cuda")
    training.add_argument("--rosters", choices=("legacy", "masked", "visible"), default="legacy")
    args = parser.parse_args()
    if args.output.exists() or any(isinstance(v, int) and v < 1 for v in vars(args).values()):
        parser.error("Use a new output directory and positive counts")
    (prepare if args.command == "prepare" else train)(args)


if __name__ == "__main__":
    main()
