"""Cross teacher and menu breadth at matched model, sample and update budgets."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from .frozen_preview_distill import score_holdout, scores_for
from .native_preview_search import ANCHOR
from .pikapro_league import load_policy
from .pikapro_paired_lineups import target
from .showdown_preview_panel import CORE_MENU, EXECUTORS
from .terminal_gate_audit import digest


MENU_GROUPS = {"core": CORE_MENU, "full": tuple(range(12))}


def load_samples(path, allowed):
    config, report = (read(path / name) for name in ("registration.json", "report.json"))
    splits, hashes = config["split"], report["sample_sha256"]
    if (config["pools"] != report["pools"] or report["pools"].keys() != hashes.keys()
            or set(splits) != {"train", "held"} or splits["train"].keys() & splits["held"].keys()
            or splits["train"] | splits["held"] != config["pools"]
            or len(set(config["pools"].values())) != len(hashes)
            or tuple(config["executors"]) != EXECUTORS or tuple(config["core_menu"]) != CORE_MENU):
        raise ValueError("Invalid or overlapping Showdown terminal folds")
    groups = {}
    for fold, roots in splits.items():
        parts = []
        for root in roots:
            file = path / "samples" / f"{root}.npz"
            if digest(file) != hashes[root]:
                raise ValueError(f"An archived Showdown label changed at {root}")
            with np.load(file, allow_pickle=False) as data:
                obs, menu, terminal = (data[name] for name in ("obs", "menu", "terminal"))
            if (obs.ndim != 1 or not np.isfinite(obs).all() or menu.shape != (12,) or len(set(menu)) != 12
                    or not np.issubdtype(menu.dtype, np.integer) or not ((0 <= menu) & (menu < len(allowed))).all()
                    or terminal.shape != (2, 2, 12) or not np.isin(terminal, (0, .5, 1)).all()):
                raise ValueError(f"An archived terminal panel is invalid at {root}")
            parts.append((obs, menu, terminal))
        groups[fold] = tuple(np.stack(values) for values in zip(*parts, strict=True))
    return groups


@torch.inference_mode()
def hold(model, obs, menu, outcomes):
    values = scores_for(model.eval(), obs, menu)
    result = {}
    for i, teacher in enumerate(EXECUTORS):
        result[teacher] = {name: score_holdout(values[:, cols], outcomes[:, i, :, :][:, :, cols])
                           for name, cols in MENU_GROUPS.items()}
    return result


def contrast(a, b):
    pairs = [x-y for x, y in zip(a["per_pool"], b["per_pool"], strict=True)]
    return {"gain": mean(pairs), "ci95": mean_ci(pairs)}


def train(args):
    if (args.output.exists() or args.updates < 1 or args.batch % 4 or args.batch < 4
            or len(set(args.start)) != len(args.start) or args.fit_count is not None and args.fit_count < 1):
        raise ValueError("Use a new output, unique starts and a positive batch divisible by four")
    old_registration = read(args.rehearsal / "registration.json")
    allowed = np.asarray(old_registration["allowed"])
    old_data = args.rehearsal / "train.npz"
    if (digest(old_data) != read(args.rehearsal / "collection-complete.json")["shards"]["train"]
            or digest(ANCHOR) not in old_registration["source"].values()):
        raise ValueError("The registered native rehearsal changed")
    groups = load_samples(args.panel, allowed)
    obs, menus, outcomes = groups["train"]
    hx, hi, held = groups["held"]
    if args.fit_count is not None:
        if args.fit_count > len(obs):
            raise ValueError("The requested data count exceeds the registered train split")
        obs, menus, outcomes = (field[:args.fit_count] for field in (obs, menus, outcomes))
    with np.load(old_data, allow_pickle=False) as data:
        old_obs, old_menu, old_values = (data[name] for name in ("obs", "candidates", "terminal"))
    if obs.shape[1:] != old_obs.shape[1:] or obs.shape[1:] != hx.shape[1:]:
        raise ValueError("The native and Showdown observations do not match")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    x, menu, val, vm, rx, ri, ry = (torch.from_numpy(part).to(device) for part in
                                    (obs, menus, hx, hi, old_obs, old_menu, target(old_values)))
    labels = torch.from_numpy((outcomes - outcomes[..., :1]).mean(2)).to(device)
    files = (Path(__file__), ANCHOR, ANCHOR.parent / "config.json", old_data,
             *(args.rehearsal / name for name in ("registration.json", "collection-complete.json")),
             *(args.panel / name for name in ("registration.json", "report.json")),
             *(path.parent / "config.json" for path in args.start), *args.start,
             *(Path(__file__).with_name(name) for name in ("frozen_preview_distill.py", "pikapro_league.py",
                                                          "pikapro_entities.py", "pikapro_paired_lineups.py")))
    hashes = {str(path): digest(path) for path in files}
    fresh = args.batch // 4
    save(args.output / "registration.json", {"inputs": hashes, "updates": args.updates, "batch": args.batch,
         "seed": args.seed, "train": len(obs), "held": len(hx), "rehearsal_rows": len(rx),
         "showdown_draws_per_arm": args.updates * fresh, "menu_groups": MENU_GROUPS, "api_attempts": 0})
    report = {}
    for path in args.start:
        model, config = load_policy(path, allowed, device)
        width = str(config["network"]["width"])
        if width in report or model.action_context is not None:
            raise ValueError("The compared starts require distinct widths and the same observation")
        size = sum(param.numel() for param in model.parameters())
        initial = hold(model, val, vm, held)
        del model
        arms = {}
        for i, teacher in enumerate(EXECUTORS):
            for name, cols in MENU_GROUPS.items():
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                torch.manual_seed(args.seed)
                model, _ = load_policy(path, allowed, device)
                rng = torch.Generator(device=device).manual_seed(args.seed)
                optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
                model.train()
                for _ in range(args.updates):
                    old = torch.randint(len(rx), (args.batch - fresh,), generator=rng, device=device)
                    new = torch.randint(len(x), (fresh,), generator=rng, device=device)
                    rehearsal = scores_for(model, rx[old], ri[old])
                    observed = scores_for(model, x[new], menu[new][:, cols])
                    # Omit the always-zero reference from both losses.
                    loss = .75 * F.smooth_l1_loss(rehearsal[:, 1:], ry[old, 1:], beta=.20) + \
                        .25 * F.smooth_l1_loss(observed[:, 1:], labels[new, i][:, cols[1:]], beta=.20)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
                    optimizer.step()
                torch.cuda.synchronize()
                elapsed = perf_counter() - started
                key = f"{teacher}-{name}"
                arms[key] = {"held": hold(model, val, vm, held), "seconds": elapsed,
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
                folder = args.output / f"{width}-{key}"
                save(folder / "config.json", config | {"num_parameters": size,
                     "paired_lineup_anchor_sha256": hashes[str(ANCHOR)], "terminal_supervisor": teacher,
                     "terminal_train_menu": name, "terminal_train_pools": len(x)})
                torch.save(model.state_dict(), folder / "selected.pt")
                del model, optimizer, rehearsal, observed, loss
        values = {key: item["held"]["ppo"]["full"] for key, item in arms.items()}
        report[width] = {"initial": initial, "arms": arms, "parameters": size,
                         "full_minus_core": {t: contrast(values[f"{t}-full"], values[f"{t}-core"]) for t in EXECUTORS},
                         "ppo_minus_joint": {name: contrast(values[f"ppo-{name}"], values[f"joint-{name}"])
                                             for name in MENU_GROUPS}}
        print(width, report[width]["full_minus_core"], report[width]["ppo_minus_joint"], flush=True)
    if hashes != {str(path): digest(path) for path in files}:
        raise RuntimeError("A registered fit input changed")
    save(args.output / "report.json", {"models": report, "train": len(x), "held": len(hx),
         "draws_per_arm": args.updates * args.batch, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "rehearsal", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--start", required=True, action="append", type=Path)
    parser.add_argument("--fit-count", type=int)
    for name, default in (("batch", 192), ("updates", 700), ("seed", 20261130)):
        parser.add_argument(f"--{name}", type=int, default=default)
    train(parser.parse_args())
