"""Scale capacity at fixed sampled terminal labels and fixed Preview proposals."""

import argparse
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..draft_league import read, save
from .pikapro_league import load_policy
from .pikapro_paired_lineups import evaluate_holdout, selected_index, target


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def benchmark(args):
    if args.output.exists() or args.updates < 1 or args.batch < 1 or len(set(args.start)) != len(args.start):
        raise ValueError("Use a fresh output directory, distinct checkpoints and positive training settings")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    panel = read(args.data / "collection-complete.json")
    registration = args.data / "registration.json"
    allowed = np.asarray(read(registration)["allowed"])
    files = [Path(__file__), Path(__file__).with_name("pikapro_paired_lineups.py"), registration,
             args.data / "collection-complete.json", args.menu_anchor, *args.start]
    files.extend(path.parent / "config.json" for path in args.start)
    data = {}
    for key in ("train", "held"):
        path = args.data / f"{key}.npz"
        if digest(path) != panel["shards"][key]:
            raise ValueError("The registered paired outcome archive changed")
        with np.load(path) as datafile:
            data[key] = tuple(datafile[name] for name in ("obs", "candidates", "terminal"))
        files.append(path)
    provenance = {str(path): digest(path) for path in files}
    menu_hash = provenance[str(args.menu_anchor)]
    if menu_hash not in read(registration)["source"].values():
        raise ValueError("Menu anchor differs from the one that created the terminal labels")
    x, menu, terminals = data["train"]
    train_obs, train_menu = (torch.from_numpy(array).to(device) for array in (x, menu))
    labels = torch.from_numpy(target(terminals)).to(device, dtype=torch.float32)
    x, menu, held_terminals = data["held"]
    test_obs, test_menu = (torch.from_numpy(array).to(device) for array in (x, menu))
    save(args.output / "registration.json", {"provenance": provenance, "updates": args.updates,
         "batch": args.batch, "seed": args.seed, "api_attempts": 0})
    results = {}
    for path in args.start:
        torch.cuda.reset_peak_memory_stats(device)
        began = perf_counter()
        model, config = load_policy(path, allowed, device)
        if model.action_context is not None or config["architecture"] != "entity":
            raise ValueError("The width experiment requires public entity observation checkpoints")
        random = torch.Generator(device=device).manual_seed(args.seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
        model.train()
        for _ in range(args.updates):
            ids = torch.randint(len(train_obs), (args.batch,), device=device, generator=random)
            logits, _ = model(train_obs[ids])
            scores = logits.gather(1, train_menu[ids])
            loss = nn.functional.smooth_l1_loss(scores - scores[:, :1], labels[ids], beta=.20)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .8)
            optimizer.step()
        torch.cuda.synchronize()
        train_seconds = perf_counter() - began
        model.eval()
        with torch.inference_mode():
            logits, _ = model(test_obs)
            pred = logits.gather(1, test_menu)
            selection = selected_index(pred - pred[:, :1]).cpu().numpy()
        count = config["num_parameters"]
        folder = args.output / f"width-{config['network']['width']}"
        save(folder / "config.json", config | {"paired_lineup_anchor_sha256": menu_hash,
             "paired_lineup_training_pools": len(train_obs) // 2, "updates": args.updates})
        torch.save(model.state_dict(), folder / "selected.pt")
        result = evaluate_holdout(held_terminals, selection) | {"parameters": count,
                 "fit_seconds_including_load": train_seconds, "weights_bytes": (folder / "selected.pt").stat().st_size,
                 "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device), "sample_draws": args.batch * args.updates}
        results[folder.name] = result
        print(folder.name, result, flush=True)
        del optimizer, model, loss, logits, pred, scores
    if provenance != {str(path): digest(path) for path in files}:
        raise RuntimeError("The locked experiment inputs changed")
    save(args.output / "report.json", {"capacity": results, "showdown_acceptance_pools": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "menu-anchor", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--start", type=Path, action="append", required=True)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--updates", type=int, default=240)
    parser.add_argument("--seed", type=int, default=915754)
    benchmark(parser.parse_args())
