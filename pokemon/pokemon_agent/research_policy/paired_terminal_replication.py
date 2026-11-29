"""Replicate the locked 100M intervention in fixed-opening full matches."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..sim import fingerprint
from . import paired_terminal_distribution_qualification as pilot
from .terminal_gate_audit import digest


MODEL = "100m"
ACTIVE = "100m-active"
SHADOW = "100m-shadow"
ARMS = ["frozen", SHADOW, ACTIVE]
PILOT = Path("benchmark_results/policy-lab/distribution-qualification-v57-rerun")
REGISTRY = Path("../../archive/registry")


def evaluate(root, cards, args, spec):
    with patch.multiple(pilot, MODELS=(MODEL,), ARMS=ARMS):
        return pilot.evaluate(root, cards, args, spec)


def lock(args, cards, spec, design):
    with patch.object(pilot, "MODELS", (MODEL,)):
        locked = pilot.lock(args, cards, spec, design)
    inputs = locked["distribution_qualification"]["inputs"]
    inputs.update({str(path): digest(path) for path in (Path(__file__), PILOT / "audit.json", PILOT / "design.json")})
    for name, checksum in design["pilot_inputs"].items():
        if inputs.get(name) != checksum:
            raise ValueError("The pilot provenance changed")
    return locked


def run(args):
    design = read(args.design)
    reference = read(PILOT / "design.json")
    if (design["method"] != pilot.method() or design["models"] != {MODEL: reference["models"][MODEL]}
            or design["arms"] != ARMS or design["max_api_attempts"] or design["acceptance_pools"]):
        raise ValueError("Replication must use the pilot candidate and research-only protocol")
    cards, spec = read(CATALOG), read(pilot.fixtures.SPEC)
    known = set().union(*(used_pools(cards, path) for path in (Path("."), REGISTRY, *args.prior_workspace)))
    panels = design["groups"]
    if len({panel["opponent"] for panel in panels.values()}) != len(panels):
        raise ValueError("Register a single panel per opponent")
    panel = panels[args.group]
    args.opponent = panel["opponent"]
    args.pairs, args.workers = panel["pairs"], panel["workers"]
    args.teacher = args.lineup = pilot.fixtures.DRAFT
    args.opponents, args.arms, args.deepseek = [args.opponent], ARMS, None
    args.checkpoint = args.opponent_checkpoint = args.position_model = None
    args.opening_world_screen = args.preview_reserves = args.native_preview = False
    args.models = {MODEL: Path(design["models"][MODEL]["path"])}
    output = args.design.parent / args.group
    if (output.exists() or not 1 <= args.workers <= args.pairs or args.opponent not in pilot.OPPONENTS):
        raise ValueError("Use a fresh output, a registered opponent and bounded parallelism")
    pools = pools_for(cards, range(panel["seed"], panel["seed"] + args.pairs))
    if not known.isdisjoint(pools.values()) or fingerprint(list(pools.values())) != panel["pool_order_sha256"]:
        raise ValueError("The replication requires its registered independent pools")
    frozen = lock(args, cards, spec, design)
    save(output / "registration.json", {"pools": pools, "frozen": frozen, "max_api_attempts": 0,
         "stage": "independent development replication with original search and one compute-matched shadow"})
    records = {arm: {} for arm in ARMS}
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        pending = {executor.submit(evaluate, int(root), cards, args, spec): root for root in pools}
        try:
            for task in as_completed(pending):
                root = pending[task]
                block, cpu = task.result()
                for arm, pair in block.items():
                    records[arm][root] = {args.opponent: pair}
                save(output / "batches" / f"{root}.json", block | {"python_cpu": cpu})
                wins = [sum(game["winner"] == game["actor"] for game in block[arm]) for arm in ARMS]
                print(f"{args.group} pool {root} swapped wins {wins}", flush=True)
        except BaseException:
            for task in pending:
                task.cancel()
            raise
    if lock(args, cards, spec, design) != frozen:
        raise RuntimeError("The replicated inputs changed")
    save(output / "matches.json", {"pools": pools, "records": records, "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "ace-trainer", "quicksilver", "source", "runtime"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("abra-source", "parser-source", "parser-runtime", "lab-source", "lab-runtime"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--group", required=True)
    parser.add_argument("--prior-workspace", action="append", type=Path, default=[])
    run(parser.parse_args())
