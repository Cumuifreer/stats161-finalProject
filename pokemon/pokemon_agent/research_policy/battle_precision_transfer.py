"""Compare the same early training menus with two or eight terminal draws per target."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from ..draft_last_pick import mean_ci
from ..draft_league import read, save
from . import battle_action_effect_train as effect
from . import battle_precision_audit as precision
from .terminal_gate_audit import digest


TARGET_DRAWS = (2, 8)
LR = 1e-5
SCHEDULE = (300, 600)
BATCH = 64
NEW_DRAWS_PER_BATCH = 16
SEED = 45179


def dense(row, average, halves):
    n = len(row["indices"])
    fill = effect.WIDTH - n
    search = np.asarray(row["search"], dtype=np.float32)
    margins = np.stack((search.mean(0), search.min(0)), axis=-1)
    return {"obs": np.asarray(row["obs"], dtype=np.float32),
            "actions": np.pad(row["indices"], (0, fill), constant_values=row["indices"][0]),
            "margins": np.pad(margins, ((0, fill), (0, 0))),
            "target": np.pad(np.asarray(average, dtype=np.float32), ((0, fill), (0, 0))),
            "halves": np.pad(np.asarray(halves, dtype=np.float32), ((0, fill), (0, 0))),
            "valid": np.arange(effect.WIDTH) < n}


def fetch(paths, *, legacy=False):
    frames, hashes, seen = {}, {}, set()
    for panel in paths:
        reg, report = (panel / n for n in ("registration.json", "report.json"))
        initial, done = read(reg), read(report)
        fold = initial["split"]
        pools = initial["pools"]
        if (not initial["action_effect" if legacy else "precision"]
                or (legacy and fold != "train") or initial["api_attempts"] or done["pools"] != pools
                or pools.keys() != done["samples"].keys() or done["completed_source_games"] != len(pools) * 2
                or len(set(pools.values())) != len(pools) or not seen.isdisjoint(pools.values())):
            raise ValueError("Expected disjoint registered development panels and training-only legacy data")
        seen.update(pools.values())
        hashes.update({str(path): digest(path) for path in (reg, report)})
        for root, checksum in done["samples"].items():
            path = panel / "samples" / f"{root}.json"
            match = read(path)
            if digest(path) != checksum or set(match) != {"p1", "p2"}:
                raise ValueError("A sample changed or lost a paired seat")
            hashes[str(path)] = checksum
            for seat, game in match.items():
                for row in game["frames"]:
                    if row["turn"] not in (1, 2):
                        continue
                    meta = (pools[root], initial["opponent"])
                    if legacy:
                        frames.setdefault("legacy", []).append((*meta, effect.frame(row, "train", seat)))
                    else:
                        weights, _, _, _ = precision.unpack(row, fold, seat)
                        full = np.einsum("g,gda->da", weights, np.asarray(row["terminal"]))
                        short = np.einsum("g,gda->da", weights, np.asarray(row["material"]))
                        if fold == "held":
                            terminal = full[8:]
                            fragments = terminal.reshape(2, 4, -1).mean(1).T
                            y = np.stack((terminal.mean(0), short[8:16].mean(0)), axis=1)
                            frames.setdefault("held", []).append((*meta, dense(row, y, fragments)))
                        else:
                            for n in TARGET_DRAWS:
                                y = np.stack((full[:n].mean(0), short[:8].mean(0)), axis=1)
                                fragments = np.repeat(y[:, :1], 2, axis=1)
                                frames.setdefault(str(n), []).append((*meta, dense(row, y, fragments)))
    return frames, hashes, seen


def optimize(model, old, pilot, held, meta):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    count = len(old["obs"]), len(pilot["obs"])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started, elapsed, curve = perf_counter(), 0., []
    for step in range(1, SCHEDULE[-1] + 1):
        model.train()
        previous = torch.randint(count[0], (BATCH - NEW_DRAWS_PER_BATCH,), generator=rng, device="cuda")
        recent = torch.randint(count[1], (NEW_DRAWS_PER_BATCH,), generator=rng, device="cuda")
        record = {key: torch.cat((value[previous], pilot[key][recent])) for key, value in old.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            terminal, material = model(record["obs"], record["actions"], record["margins"])
            loss = effect.objective(terminal.float(), material.float(), record, "paired")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step in SCHEDULE:
            torch.cuda.synchronize()
            elapsed += perf_counter() - started
            measured = effect.evaluate(effect.predict(model, held), held, meta)
            curve.append({"step": step, "seconds": elapsed, **measured})
            started = perf_counter()
    return {"training_seconds": elapsed, "draws": SCHEDULE[-1] * BATCH, "curve": curve,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated()}


def run(args):
    if args.output.exists():
        raise ValueError("Use a fresh early precision transfer output")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    new, lock, current = fetch(args.panel)
    old, references, previous = fetch(args.legacy, legacy=True)
    if (not current.isdisjoint(previous) or not all(new.get(key) for key in ("2", "8", "held"))
            or len(new["2"]) != len(new["8"])):
        raise ValueError("Early label transfer requires balanced training alongside fresh held pools")
    train_opponents = {rival for _, rival, _ in (*old["legacy"], *new["2"])}
    if any(rival in train_opponents for _, rival, _ in new["held"]):
        raise ValueError("Held opponent policies cannot provide optimization examples")
    lock.update(references)
    paths = (Path(__file__), Path(effect.__file__), Path(precision.__file__), *args.parent,
             *(path.parent / "config.json" for path in args.parent))
    lock.update({str(path): digest(path) for path in paths})
    save(args.output / "registration.json", {"inputs": lock, "early_legacy": len(old["legacy"]),
              "early_pilot": len(new["2"]), "held": len(new["held"]), "new_per_batch": NEW_DRAWS_PER_BATCH,
              "seed": SEED, "lr": LR, "schedule": SCHEDULE, "batch": BATCH,
              "target_draws": TARGET_DRAWS, "scope": "same menus and updates, independent held simulator draws"})
    legacy = effect.table(old["legacy"], "cuda")
    held = effect.table(new["held"], "cuda")
    pilots = {n: effect.table(new[str(n)], "cuda") for n in TARGET_DRAWS}
    results = {}
    for path in args.parent:
        config = read(path.parent / "config.json")
        width = config["network"]["width"]
        if str(width) in results:
            raise ValueError("Use independently configured widths")
        report = {}
        for n in TARGET_DRAWS:
            torch.manual_seed(SEED)
            model, _ = effect.load(path, "cuda")
            if n == TARGET_DRAWS[0]:
                report["parent"] = effect.evaluate(effect.predict(model, held), held, new["held"])
            stats = optimize(model, legacy, pilots[n], held, new["held"])
            folder = args.output / f"w{width}-draws{n}"
            save(folder / "config.json", config | {"precision_target_draws": n})
            weight = folder / "selected.pt"
            torch.save(model.state_dict(), weight)
            report[str(n)] = stats | {"weight_sha256": digest(weight)}
            last = stats["curve"][-1]
            print(width, n, last["gap_mae"], last["simulated_gain"], flush=True)
        base = report["2"]["curve"][-1]["gains_by_pool"]
        rich = report["8"]["curve"][-1]["gains_by_pool"]
        values = [rich[pool] - outcome for pool, outcome in base.items()]
        report["eight_vs_two"] = {"gain": mean(values), "ci95": mean_ci(values)}
        results[str(width)] = report
    if any(digest(Path(path)) != expected for path, expected in lock.items()):
        raise RuntimeError("One of the locked label transfer inputs changed")
    save(args.output / "report.json", {"widths": results, "api_attempts": 0,
                                      "scope": "simulation with independent final eight terminal draws"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True, action="append")
    parser.add_argument("--legacy", type=Path, required=True, action="append")
    parser.add_argument("--parent", type=Path, required=True, action="append")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
