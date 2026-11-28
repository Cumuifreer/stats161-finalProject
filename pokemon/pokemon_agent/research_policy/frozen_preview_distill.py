"""Compare frozen-search and Joint Preview targets at equal model and data budgets."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from .native_preview_search import ANCHOR
from .pikapro_league import load_policy
from .pikapro_paired_lineups import selected_index, target
from .pikapro_paired_width import digest


def load_panel(path):
    registration = read(path / "registration.json")
    report = read(path / "report.json")
    pools = registration["pools"]
    if pools != report["pools"] or pools.keys() != report["sample_sha256"].keys():
        raise ValueError("Missing registered terminal labels")
    splits = registration["split"]
    if (set(splits) != {"train", "held"} or set(splits["train"]) & set(splits["held"])
            or splits["train"] | splits["held"] != pools
            or len(set(pools.values())) != len(pools)):
        raise ValueError("The held pool split overlaps training")
    result = {}
    for name, keys in splits.items():
        rows = []
        for root in keys:
            source = path / "samples" / f"{root}.npz"
            if digest(source) != report["sample_sha256"][root]:
                raise ValueError(f"The locked labels at {root} changed")
            with np.load(source, allow_pickle=False) as data:
                row = tuple(data[key] for key in ("obs", "menu", "frozen", "joint"))
            if (row[0].ndim != 1 or row[1].shape != (3,) or row[2].shape != (2, 3)
                    or row[3].shape != row[2].shape or len(set(row[1].tolist())) != 3
                    or any(not np.isin(value, (0, .5, 1)).all() for value in row[2:])):
                raise ValueError(f"Invalid terminal row: {root}")
            rows.append(row)
        result[name] = tuple(np.stack(group) for group in zip(*rows, strict=True))
    return result


def scores_for(model, observation, legal):
    scores = model(observation)[0].gather(1, legal)
    return scores - scores[:, :1]


def score_holdout(estimate, terminal):
    prediction = selected_index(estimate).cpu().numpy()
    outcomes = terminal.mean(1)
    indexes = np.arange(len(outcomes))
    difference = (outcomes[indexes, prediction] - outcomes[:, 0]).tolist()
    return {"anchor_mean": float(outcomes[:, 0].mean()), "selected_mean": float(outcomes[indexes, prediction].mean()),
            "gain": mean(difference), "paired_ci95": mean_ci(difference), "per_pool": difference,
            "changed": int(np.count_nonzero(prediction)),
            "absolute_delta_error": float(np.mean(np.abs(estimate.cpu().numpy() - (outcomes - outcomes[:, :1]))))}


def train(args):
    if (args.output.exists() or not 0 < args.fresh < args.batch or args.updates < 1
            or len(set(args.start)) != len(args.start)):
        raise ValueError("Use a fresh output and positive distinct training settings")
    old_register = read(args.native / "registration.json")
    allowed = np.asarray(old_register["allowed"])
    old_train = args.native / "train.npz"
    old_report = read(args.native / "collection-complete.json")
    if digest(old_train) != old_report["shards"]["train"] or digest(ANCHOR) not in old_register["source"].values():
        raise ValueError("Original native rehearsal inputs changed")
    panels = []
    used = set()
    for panel in args.panel:
        fingerprint = set(read(panel / "registration.json")["pools"].values())
        if not used.isdisjoint(fingerprint):
            raise ValueError("A pooled donor appears in more than one training panel")
        used.update(fingerprint)
        panels.append(load_panel(panel))
    fresh_panel = {name: tuple(np.concatenate(parts) for parts in zip(*(panel[name] for panel in panels), strict=True))
                   for name in ("train", "held")}
    x, indexes, frozen, joint = fresh_panel["train"]
    hx, hi, hfrozen, hjoint = fresh_panel["held"]
    if args.fit_count is not None:
        if not 1 <= args.fit_count <= len(x):
            raise ValueError("Preview distillation fit count exceeds the registered training split")
        x, indexes, frozen, joint = (values[:args.fit_count] for values in (x, indexes, frozen, joint))
    with np.load(old_train, allow_pickle=False) as archive:
        rx, ri, native_terminal = (archive[key] for key in ("obs", "candidates", "terminal"))
    ry = target(native_terminal)
    if x.shape[1:] != rx.shape[1:] or not all(np.isin(menu, np.arange(len(allowed))).all()
                                               for menu in (indexes, hi, ri)):
        raise ValueError("The terminal panels have incompatible encoding")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    tx, ti, vx, vi, rx, ri, ry = (torch.from_numpy(value).to(device) for value in (x, indexes, hx, hi, rx, ri, ry))
    params = (*(panel / name for panel in args.panel for name in ("registration.json", "report.json")),
              args.native / "registration.json",
              args.native / "collection-complete.json", old_train, ANCHOR, Path(__file__),
              *(path.parent / "config.json" for path in args.start), *args.start)
    snapshot = {str(path): digest(path) for path in params}
    save(args.output / "registration.json", {"inputs": snapshot, "updates": args.updates,
         "batch": args.batch, "fresh_per_batch": args.fresh, "training_pools": len(x),
         "held_pools": len(hx), "rng": args.seed, "api_attempts": 0})
    scores = {}
    for start in args.start:
        model, config = load_policy(start, allowed, device)
        width = config["network"]["width"]
        parameters = sum(p.numel() for p in model.parameters())
        if model.action_context is not None:
            raise ValueError("Only native public Preview encoders are supported")
        with torch.inference_mode():
            before = score_holdout(scores_for(model.eval(), vx, vi), hfrozen)
        controls = {}
        for name, objectives in (("joint", joint), ("frozen", frozen)):
            del model
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            torch.manual_seed(args.seed)
            model, _ = load_policy(start, allowed, device)
            label = torch.from_numpy((objectives - objectives[:, :, :1]).mean(1)).to(device)
            rng = torch.Generator(device=device).manual_seed(args.seed)
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
            for _ in range(args.updates):
                old = torch.randint(len(rx), (args.batch - args.fresh,), generator=rng, device=device)
                new = torch.randint(len(tx), (args.fresh,), generator=rng, device=device)
                rehearsal = scores_for(model, rx[old], ri[old])
                actual = scores_for(model, tx[new], ti[new])
                loss = .75 * F.smooth_l1_loss(rehearsal, ry[old], beta=.20) + \
                    .25 * F.smooth_l1_loss(actual, label[new], beta=.20)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
                optimizer.step()
            torch.cuda.synchronize()
            duration = perf_counter() - started
            with torch.inference_mode():
                prediction = scores_for(model.eval(), vx, vi)
                controls[name] = {"held_frozen": score_holdout(prediction, hfrozen),
                                  "held_joint": score_holdout(prediction, hjoint), "seconds": duration,
                                  "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
            folder = args.output / f"{width}-{name}"
            save(folder / "config.json", config | {"paired_lineup_anchor_sha256": snapshot[str(ANCHOR)],
                 "terminal_supervisor": name, "held_showdown_pools": len(hx), "num_parameters": parameters})
            torch.save(model.state_dict(), folder / "selected.pt")
            del optimizer, loss, rehearsal, actual
        paired = [a - b for a, b in zip(controls["frozen"]["held_frozen"]["per_pool"],
                                       controls["joint"]["held_frozen"]["per_pool"], strict=True)]
        scores[str(width)] = {"initial": before, "controls": controls, "parameters": parameters,
                              "frozen_vs_joint": {"gain": mean(paired), "paired_ci95": mean_ci(paired)}}
        print(width, scores[str(width)]["frozen_vs_joint"], flush=True)
    if snapshot != {str(path): digest(path) for path in params}:
        raise RuntimeError("The registered training inputs changed")
    save(args.output / "report.json", {"models": scores, "train": len(x), "held": len(hx),
         "old_native_rows": len(rx), "total_draws_per_arm": args.batch * args.updates,
         "showdown_draws_per_arm": args.fresh * args.updates, "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--fit-count", type=int)
    parser.add_argument("--start", type=Path, action="append", required=True)
    for name, default in (("batch", 192), ("fresh", 48), ("updates", 450), ("seed", 20261128)):
        parser.add_argument(f"--{name}", type=int, default=default)
    train(parser.parse_args())
