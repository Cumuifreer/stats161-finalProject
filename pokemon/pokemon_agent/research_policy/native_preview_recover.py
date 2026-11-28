"""Rebuild development aggregates when only unreferenced TUI code changed."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..planning_bench import paired_gain
from ..sim import SEATS
from ..strength import summarize
from .audit_scout_batches import LAB_DIRECTORY
from .reply_guard_fixed_setup import lock
from .terminal_gate_audit import digest


UI_MODULES = {"console_jobs", "testing_console"}


def verify_snapshot(snapshot, registered, previous_console, source):
    actual, expected = (state["files"] for state in (snapshot, registered))
    if actual.keys() != expected.keys():
        raise RuntimeError("The inventory of registered source files changed")
    changed = {name for name, value in actual.items() if expected[name] != value}
    permitted = {str(LAB_DIRECTORY / f"{name}.py") for name in UI_MODULES}
    if changed != permitted:
        raise RuntimeError(f"Unexpected source differences: {sorted(changed - permitted)}")
    with ZipFile(previous_console) as archive:
        for name in changed:
            member = Path(name).relative_to(LAB_DIRECTORY.parent).as_posix()
            if sha256(archive.read(member)).hexdigest() != expected[name]:
                raise RuntimeError(f"Archived TUI source does not match registration: {member}")
    archived_hashes = {name: expected[name] for name in changed}
    restored = snapshot | {"files": actual | archived_hashes}
    if restored != registered:
        raise RuntimeError("Registered policy, model, settings or runtime changed")

    for path in source.rglob("*.py"):
        if path.stem in UI_MODULES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            modules = [entry.name for entry in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            if any(module.rsplit(".", 1)[-1] in UI_MODULES for module in modules):
                raise RuntimeError(f"The benchmark imports the changed TUI code: {path}")
    return {name: {"registered": expected[name], "current": actual[name]} for name in sorted(changed)}


def recover(run, fixtures, previous_console):
    registration = read(run / "registration.json")
    registered = registration["frozen"]
    output = run / "audited-development.json"
    if (run / "matches.json").exists() or output.exists():
        raise FileExistsError("Keep the existing benchmark aggregate")
    cards = read(CATALOG)
    pools = registration["pools"]
    if pools != {str(seed): value for seed, value in pools_for(cards, map(int, pools)).items()}:
        raise RuntimeError("The registered card pools did not reproduce")
    args = SimpleNamespace(
        ace_trainer=fixtures / "strength-ace-b74574a", quicksilver=fixtures / "quicksilver-hok-public",
        teacher=Path("checkpoints/research-learn80/preview-outcome-v1"),
        lineup=Path("checkpoints/research-learn80/preview-outcome-v1"),
        abra_source=fixtures / "abra-cc54b90-review", parser_source=fixtures / "vgc-bench-d79f953-review",
        parser_runtime=fixtures.parent / "runtime-vgc-parser", lab_source=fixtures / "champions-lab-09d5998-review",
        lab_runtime=fixtures.parent / "runtime-champions-lab-09d5998", source=fixtures / "pikapro-0.2.0-review",
        deepseek=registered["deepseek_model"], opponents=registered["opponents"], pairs=registered["pairs"],
        workers=registered["workers"], arms=registered["arms"], native_preview=True,
        native_preview_backend=registered["native_preview"]["backend"],
        native_preview_device=registered["native_preview"]["device"], checkpoint=None,
        position_model=None, opening_world_screen=False, opponent_checkpoint=None, preview_reserves=False,
    )
    candidate = read(Path("checkpoints/research80/draft-bundles-candidate.json"))
    snapshot = lock(args, cards, candidate)
    ui_changes = verify_snapshot(snapshot, registered, previous_console, LAB_DIRECTORY)
    records = {arm: {root: {} for root in pools} for arm in args.arms}
    batches = {f"{root}-{rival}.json": (root, rival) for root in pools for rival in args.opponents}
    if set(batches) != {path.name for path in (run / "batches").glob("*.json")}:
        raise RuntimeError("Saved batches do not cover exactly the registered pools and opponents")
    hashes, cpu_seconds = {}, 0.0
    for name, (root, rival) in batches.items():
        file = run / "batches" / name
        payload = read(file)
        hashes[name] = digest(file)
        cpu_seconds += payload["python_cpu"]
        for arm in args.arms:
            games = payload[arm]
            if len(games) != len(SEATS) or {game["actor"] for game in games} != set(SEATS):
                raise RuntimeError(f"Missing seat swap: {name} {arm}")
            records[arm][root][rival] = games
    report = {arm: {rival: summarize([row[rival] for row in data.values()]) for rival in args.opponents}
              for arm, data in records.items()}
    control, candidate = args.arms
    for rival, row in report[candidate].items():
        row["gain"] = paired_gain(records[candidate], records[control], rival)
    save(output, {"pools": pools, "report": report, "records": records, "stage": registration["stage"],
                  "python_worker_cpu_seconds": cpu_seconds,
                  "source_audit": {"registered_inputs_verified": True, "batch_sha256": hashes,
                                   "unreferenced_ui_changes": ui_changes,
                                   "prior_console_archive_sha256": digest(previous_console)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--previous-console", required=True, type=Path)
    args = parser.parse_args()
    recover(args.run, args.fixtures, args.previous_console)
