"""Fit a shared lineup scorer with ordered leads and symmetric reserves."""

import argparse
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..draft_league import read, save
from .pikapro_entities import EntityPolicy, MONS, ROW
from .pikapro_league import load_policy
from .pikapro_paired_lineups import evaluate_holdout, selected_index, target
from .pikapro_portable import native
from .pikapro_selfplay import shared_actions


HEAD = "role-shared-lineup"
LATENT = 96


class RoleLineupValue(nn.Module):
    """Share parameters across all combinations of six public roster slots."""

    action_context = None

    def __init__(self, entity, space, allowed):
        super().__init__()
        width = entity.mon.out_features
        self.entity = entity
        entity.policy = nn.Identity()
        entity.value = nn.Identity()
        self.project = nn.Sequential(nn.Linear(width, LATENT), nn.LayerNorm(LATENT))
        self.context = nn.Linear(width, LATENT)
        self.score = nn.Sequential(nn.Linear(7 * LATENT, 192), nn.GELU(), nn.Linear(192, 1))
        preview = [i for i, choice in enumerate(allowed) if choice >= space.joint_size]
        orders = [(0, 0, 0, 0)] * len(allowed)
        for index in preview:
            orders[index] = tuple(space.preview_order(int(allowed[index] - space.joint_size)))
        self.register_buffer("orders", torch.tensor(orders, dtype=torch.long), persistent=False)
        self.register_buffer("preview", torch.tensor(preview, dtype=torch.long), persistent=False)

    def score_menu(self, observation, indices):
        team = observation[:, :MONS * ROW].reshape(-1, MONS, ROW)
        players = self.project(self.entity.mon(team))
        own, foe = players[:, :6], players[:, 6:]
        match = own @ foe.transpose(1, 2) / LATENT ** .5
        visible = team[:, None, 6:, 0] > 0
        own = own + match.masked_fill(~visible, -10000.).softmax(-1) @ foe
        roles = self.orders[indices]
        batch = torch.arange(len(own), device=own.device)[:, None, None]
        left, right, back_a, back_b = own[batch, roles].unbind(dim=-2)
        context = self.context(self.entity.context(observation))[:, None].expand_as(left)
        features = torch.cat((left, right, (back_a + back_b) / 2, (back_a - back_b).abs(),
                              left * right, back_a * back_b, context), dim=-1)
        return self.score(features).squeeze(-1)

    def forward(self, observation):
        matrix = observation.reshape(-1, observation.shape[-1])
        order = self.preview[None].expand(len(matrix), -1)
        logits = observation.new_zeros((len(matrix), len(self.orders)))
        logits.scatter_(1, order, self.score_menu(matrix, order))
        return logits.reshape(*observation.shape[:-1], -1), observation.new_zeros(observation.shape[:-1])


def even_scores(model, observation, indices):
    return model(observation)[0].gather(1, indices)


def load_role(path, space, allowed, device):
    config = read(path.parent / "config.json")
    if config["lineup_head"] != HEAD or config["action_indices"] != allowed.tolist():
        raise ValueError("The role scorer differs from the fixed Preview action layout")
    model = RoleLineupValue(EntityPolicy(**config["network"]), space, allowed)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def train(args):
    if args.output.exists() or min(args.updates, args.batch) < 1:
        raise ValueError("Choose a fresh output directory and positive training settings")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    pikapro, _, wheel = native(args.source, args.runtime)
    space = pikapro.ActionSpace("gen9vgc")
    allowed = shared_actions(space)
    registered = args.data / "registration.json"
    complete = args.data / "collection-complete.json"
    panel = read(registered)
    if panel["allowed"] != allowed.tolist() or digest(args.anchor) not in panel["source"].values():
        raise ValueError("The anchor or action layout differs from the paired terminal panel")
    data, paths = {}, [Path(__file__), registered, complete, args.anchor, args.anchor.parent / "config.json"]
    for split in ("train", "held"):
        path = args.data / f"{split}.npz"
        if digest(path) != read(complete)["shards"][split]:
            raise ValueError("A registered paired terminal shard changed")
        with np.load(path) as archive:
            data[split] = tuple(archive[name] for name in ("obs", "candidates", "terminal"))
        paths.append(path)
    hashes = {str(path): digest(path) for path in paths}
    save(args.output / "registration.json", {"inputs": hashes, "wheel_sha256": wheel["sha256"],
         "updates": args.updates, "batch": args.batch, "seed": args.seed, "api_attempts": 0})
    x, actions, outcome = data["train"]
    x, actions = (torch.from_numpy(a).to(device) for a in (x, actions))
    labels = torch.as_tensor(target(outcome), dtype=torch.float32, device=device)
    held, proposals, held_outcome = data["held"]
    held, proposals = (torch.from_numpy(a).to(device) for a in (held, proposals))
    if not np.all(allowed[np.concatenate((data["train"][1], data["held"][1]))] >= space.joint_size):
        raise ValueError("The supervised panel contains a non-Preview commitment")
    output = {}
    for name in ("dense-600", "role-frozen", "role-tuned"):
        torch.manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()
        original, config = load_policy(args.anchor, allowed, device)
        role = name != "dense-600"
        if role:
            model = RoleLineupValue(original, space, allowed).to(device)
            if name == "role-frozen":
                model.entity.requires_grad_(False)
        else:
            model = original
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=3e-5)
        rng = torch.Generator(device=device).manual_seed(args.seed)
        begun = perf_counter()
        for _ in range(args.updates):
            ids = torch.randint(len(x), (args.batch,), device=device, generator=rng)
            values = model.score_menu(x[ids], actions[ids]) if role else even_scores(model, x[ids], actions[ids])
            loss = nn.functional.smooth_l1_loss(values - values[:, :1], labels[ids], beta=.20)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, .8)
            optimizer.step()
        torch.cuda.synchronize()
        duration = perf_counter() - begun
        model.eval()
        with torch.inference_mode():
            scores = model.score_menu(held, proposals) if role else even_scores(model, held, proposals)
            picks = selected_index(scores - scores[:, :1]).cpu().numpy()
        output[name] = evaluate_holdout(held_outcome, picks) | {"seconds":duration,
                       "trainable_parameters":sum(p.numel() for p in params),
                       "parameters":sum(p.numel() for p in model.parameters()),
                       "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated()}
        folder = args.output / name
        save(folder / "config.json", config | {"lineup_head": HEAD if role else "dense",
             "paired_lineup_anchor_sha256": hashes[str(args.anchor)], "updates": args.updates})
        torch.save(model.state_dict(), folder / "selected.pt")
        print(name, output[name], flush=True)
        del model, original, params, optimizer
    if hashes != {str(path): digest(path) for path in paths}:
        raise RuntimeError("Role scorer training inputs changed")
    save(args.output / "report.json", {"arms":output,"sample_draws":args.batch * args.updates, "api_cost_usd":0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "runtime", "data", "anchor", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--seed", type=int, default=218019)
    train(parser.parse_args())
