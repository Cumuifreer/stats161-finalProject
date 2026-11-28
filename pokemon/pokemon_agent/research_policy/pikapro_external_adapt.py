"""Compare offline imitation and return-weighted updates on actual external play."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..sim import fingerprint
from . import pikapro_entities, pikapro_imitation, pikapro_selfplay
from .terminal_gate_audit import digest


ARMS = ("rehearsal", "external-bc", "external-reweighted")


def dataset(path, cards, device):
    manifest, data = pikapro_imitation.load_data(path)
    registration = read(path / "registration.json")
    if registration["catalog"] != fingerprint(cards):
        raise ValueError(f"The card catalog differs at {path}")
    tensors = {name: torch.as_tensor(data[name], device=device, dtype=dtype)
               for name, dtype in (("obs", torch.float32), ("mask", torch.bool),
                                   ("label", torch.long), ("result", torch.float32))}
    train = torch.as_tensor(np.flatnonzero(~data["held"].astype(bool)), device=device)
    held = data["held"].astype(bool)
    if "family" in data:
        subsets = {name: held & (data["family"] == i) for i, name in enumerate(registration["families"])}
    else:
        subsets = {"original": held}
    subsets = {name: torch.as_tensor(np.flatnonzero(mask), device=device) for name, mask in subsets.items()}
    if not len(train) or any(not len(part) for part in subsets.values()):
        raise ValueError(f"The original and external datasets need train and holdout rows at {path}")
    return manifest["action_indices"], tensors, train, subsets


@torch.no_grad()
def return_weights(model, source):
    values = []
    for observations in source["obs"].split(512):
        _, value = model(observations)
        values.append(value.tanh())
    return (source["result"] - torch.cat(values)).exp().clamp(.25, 4)


def validation(model, datasets, size):
    model.eval()
    return {name: pikapro_imitation.assess(model, source, held, size)
            for _, source, _, groups in datasets for name, held in groups.items()}


def fit(args, name, datasets, weights, config, states, lock, device):
    _, original, local_train, _ = datasets[0]
    _, external, external_train, _ = datasets[1]
    base_count = args.batch // 2
    sampler = torch.Generator(device=device).manual_seed(args.seed)
    model = pikapro_entities.EntityPolicy(**config["network"]).to(device)
    model.load_state_dict(states)
    optimizer = torch.optim.AdamW(model.parameters(), lr=9e-5, weight_decay=.01)
    folder = args.output / name
    save(folder / "config.json", config | {"offline_adaptation": name, "adaptation_lock": lock})
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    points = []
    for step in range(1, args.updates + 1):
        first = local_train[torch.randint(len(local_train), (base_count,), device=device, generator=sampler)]
        source, population = (original, local_train) if name == "rehearsal" else (external, external_train)
        second = population[torch.randint(len(population), (args.batch - base_count,), device=device, generator=sampler)]
        batch = {key: torch.cat((field[first], source[key][second])) for key, field in original.items()}
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, critic = model(batch["obs"])
            logits = pikapro_selfplay.masked(logits, batch["mask"])
            imitation = F.cross_entropy(logits, batch["label"], reduction="none")
            if name == "external-reweighted":
                multiplier = weights[second]
                local_loss = imitation[:base_count].sum()
                teacher_loss = (imitation[base_count:] * multiplier).sum() / multiplier.mean()
                policy_loss = (local_loss + teacher_loss) / args.batch
            else:
                policy_loss = imitation.mean()
            value_loss = F.mse_loss(critic.float().tanh(), batch["result"])
            loss = policy_loss + .10 * value_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % args.interval == 0 or step == args.updates:
            point = {"update": step, "seconds": perf_counter() - start, "holdouts": validation(model, datasets, 384)}
            points.append(point)
            print(name, point, flush=True)
    torch.save(model.state_dict(), folder / "selected.pt")
    return {"curve": points, "seconds": perf_counter() - start,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(), "draws": args.updates * args.batch}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "external", "anchor", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("updates", 900), ("interval", 300), ("batch", 384), ("seed", 45118)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if args.output.exists() or min(args.updates, args.interval, args.batch) < 2:
        parser.error("Use a fresh training directory with positive counts")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    cards = read(CATALOG)
    config = read(args.anchor.parent / "config.json")
    if config.get("architecture") != "entity" or config.get("typing") != "legacy" or config.get("rosters") != "legacy":
        raise ValueError("Adapt the basic entity policy")
    source_files = [Path(__file__), Path(pikapro_entities.__file__), Path(pikapro_selfplay.__file__),
                    Path(pikapro_imitation.__file__), args.anchor, args.anchor.parent / "config.json"]
    source_files.extend(path / name for path in (args.base, args.external) for name in ("registration.json", "completed.json"))
    lock = {str(file): digest(file) for file in source_files}
    datasets = [dataset(path, cards, device) for path in (args.base, args.external)]
    if any(indices != config["action_indices"] for indices, *_ in datasets):
        raise ValueError("Action support changed between anchor and demonstrations")
    states = torch.load(args.anchor, map_location="cpu", weights_only=True)
    model = pikapro_entities.EntityPolicy(**config["network"]).to(device).eval()
    model.load_state_dict(states)
    weights = return_weights(model, datasets[1][1])
    baseline = validation(model, datasets, 384)
    del model
    save(args.output / "registration.json", {"inputs": lock, "arms": ARMS, "batch": args.batch,
         "updates": args.updates, "seed": args.seed, "learning_rate": 9e-5, "external_fraction": .5,
         "weight_rule": "clamped exp(terminal return minus locked model value), normalized within external part",
         "weighted_inputs": "executed external actions only", "checkpoint_selection": "fixed final update",
         "api_cost_usd": 0})
    reports = {name: fit(args, name, datasets, weights, config, states, lock, device) for name in ARMS}
    if any(digest(Path(path)) != expected for path, expected in lock.items()):
        raise RuntimeError("An offline training input changed")
    save(args.output / "report.json", {"reference": baseline, "arms": reports,
         "original_training_examples": len(datasets[0][2]), "external_training_examples": len(datasets[1][2]),
         "loss": "legal policy cross-entropy plus .10 terminal value MSE"})


if __name__ == "__main__":
    main()
