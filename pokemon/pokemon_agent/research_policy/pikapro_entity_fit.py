"""Compare policy architectures or entity widths on public demonstrations."""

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


ARMS = {"flat": ("flat", 1024, 4), "entity": ("entity", 448, 7)}


def fit(args, name, specification, tensors, groups, indexing, locked):
    device = torch.device(args.device)
    architecture_name, width, blocks = specification
    settings = {"inputs": tensors["obs"].shape[-1], "actions": len(indexing), "width": width, "blocks": blocks}
    torch.manual_seed(args.seed)
    sampler = torch.Generator(device=device).manual_seed(args.seed + 1)
    architecture = (pikapro_entities.entity_model(architecture_name) if architecture_name in pikapro_entities.ENTITY_MODELS
                    else pikapro_selfplay.PolicyValue)
    model = architecture(**settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00022, weight_decay=.01)
    out = args.output / name
    start = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    parameters = sum(p.numel() for p in model.parameters())
    save(out / "config.json", {"network": settings, "architecture": architecture_name, "action_indices": indexing,
         "typing": "legacy", "rosters": "legacy", "num_parameters": parameters, "seed": args.seed,
         "torch": torch.__version__, "inputs": locked})
    train, validate = groups
    points = []
    lowest = float("inf")
    budget_lowest = float("inf")
    budget_checkpoint = None
    for step in range(1, args.updates + 1):
        selected = train[torch.randint(len(train), (args.batch,), device=device, generator=sampler)]
        group = {key: values[selected] for key, values in tensors.items()}
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            logits, value = model(group["obs"])
            probs = pikapro_selfplay.masked(logits, group["mask"])
            loss = F.cross_entropy(probs, group["label"]) + .20 * F.mse_loss(value.float().tanh(), group["result"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % args.interval == 0 or step == args.updates:
            model.eval()
            results = pikapro_imitation.assess(model, tensors, validate, min(384, args.batch))
            model.train()
            entry = {"update": step, "seconds": perf_counter() - start, **results}
            points.append(entry)
            if results["nll"] < lowest:
                lowest = results["nll"]
                torch.save(model.state_dict(), out / "selected.pt")
                selected_step = step
            if args.budget_seconds and entry["seconds"] <= args.budget_seconds and results["nll"] < budget_lowest:
                budget_lowest = results["nll"]
                budget_checkpoint = {"update": step, "seconds": entry["seconds"], "nll": budget_lowest}
                torch.save(model.state_dict(), out / "budget.pt")
            print(name, entry, flush=True)
    result = {"curves": points, "train_examples": len(train), "held_examples": len(validate), "selected_update": selected_step,
              "budget_checkpoint": budget_checkpoint,
              "parameters": parameters, "gradient_samples": args.updates*args.batch,
              "elapsed_seconds": perf_counter()-start, "api_cost_usd": 0.,
              "cuda_peak_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None}
    save(out / "training.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--entity-widths", nargs="+", type=int, help="Run only these widths, each with seven entity layers")
    modes.add_argument("--compare-heads", action="store_true", help="Compare dense and factored joint action heads")
    parser.add_argument("--budget-seconds", type=float, help="Also save the best evaluated checkpoint within this wall time")
    for key, value in (("seed", 59618), ("batch", 384), ("updates", 2400), ("interval", 400)):
        parser.add_argument(f"--{key}", type=int, default=value)
    args = parser.parse_args()
    if args.output.exists() or min(args.batch, args.updates, args.interval) < 1:
        parser.error("Use a new output and positive training counts")
    if args.budget_seconds is not None and not 0 < args.budget_seconds < float("inf"):
        parser.error("Provide a positive finite checkpoint budget")
    arms = ARMS
    if args.entity_widths:
        widths = args.entity_widths
        if len(set(widths)) != len(widths) or any(width < 8 or width % 8 for width in widths):
            parser.error("Entity widths must be distinct positive multiples of eight")
        arms = {f"entity-w{width}": ("entity", width, 7) for width in widths}
    elif args.compare_heads:
        arms = {name: (name, 448, 7) for name in pikapro_entities.ENTITY_MODELS}
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    config = args.data / "registration.json"
    completed = args.data / "completed.json"
    cards = fingerprint(read(CATALOG))
    if read(config)["catalog"] != cards:
        raise ValueError("The source demonstrations use a different card catalog")
    weights = [Path(__file__), config, completed, *(Path(module.__file__) for module in
                (pikapro_entities, pikapro_imitation, pikapro_selfplay))]
    locked = {str(path): digest(path) for path in weights}
    manifest, data = pikapro_imitation.load_data(args.data)
    if data["obs"].shape[-1] != pikapro_entities.INPUTS:
        raise ValueError("The source does not expose the expected public entity rows")
    device = torch.device(args.device)
    tensors = {"obs": torch.as_tensor(data["obs"].astype(np.float32), device=device),
               "mask": torch.as_tensor(data["mask"], device=device),
               "label": torch.as_tensor(data["label"], dtype=torch.long, device=device),
               "result": torch.as_tensor(data["result"], dtype=torch.float32, device=device)}
    groups = [torch.as_tensor(np.flatnonzero(data["held"] == split), device=device) for split in (0, 1)]
    save(args.output / "registration.json", {"inputs": locked, "architectures": arms, "updates": args.updates,
         "batch": args.batch, "seed": args.seed, "same_existing_development_split": True, "api_cost_usd": 0,
         "selected_checkpoint_budget_seconds": args.budget_seconds})
    result = {name: fit(args, name, specification, tensors, groups, manifest["action_indices"], locked)
              for name, specification in arms.items()}
    if any(digest(Path(name)) != expected for name, expected in locked.items()):
        raise RuntimeError("Inputs changed during the comparison")
    save(args.output / "report.json", result)


if __name__ == "__main__":
    main()
