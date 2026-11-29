"""Recover complete scout studies after the added console files changed the broad lock."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
from types import SimpleNamespace

from .. import quicksilver80
from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..planning_bench import paired_gain
from ..strength import summarize
from ..strength85 import FROZEN_PACKAGE
from . import scout_matches


CONSOLE_FILES = {"console_jobs.py", "console_worker.py", "testing_console.py"}
LAB_DIRECTORY = Path(__file__).resolve().parents[1]


def audit(folder, fixtures, checkpoint):
    registration = read(folder / "registration.json")
    locked = registration["frozen"]
    args = SimpleNamespace(ace_trainer=fixtures / "strength-ace-b74574a",
                           quicksilver=fixtures / "quicksilver-hok-public",
                           lineup=Path("checkpoints/research-learn80/preview-outcome-v1"),
                           opponents=locked["opponents"], pairs=locked["pairs"], workers=locked["workers"],
                           arms=locked["arms"], deepseek=locked["deepseek_model"])
    args.teacher = args.lineup
    snapshot = scout_matches.snapshot(args, read(CATALOG), locked["candidate"], checkpoint=checkpoint)
    files = snapshot["files"]
    added = set(files) - set(locked["files"])
    if added != {str(LAB_DIRECTORY / name) for name in CONSOLE_FILES}:
        raise RuntimeError("Unexpected added input")
    if "baseline70" in args.opponents and FROZEN_PACKAGE != (fixtures / "frozen70" / "pokemon_agent").resolve():
        raise RuntimeError("Run with the originally registered frozen70 package")
    for file in added:
        del files[file]
    if snapshot != locked:
        raise RuntimeError("Registered policy, weight, or fixture changed")
    for source in LAB_DIRECTORY.rglob("*.py"):
        if source.name in CONSOLE_FILES or source == Path(__file__).resolve():
            continue
        if re.search(r"\b(?:import|from)\s+[^\n]*\b(?:console_jobs|console_worker|testing_console)\b",
                     source.read_text("utf8")):
            raise RuntimeError(f"Unexpected console dependency in {source}")
    records = {arm: {root: {} for root in registration["pools"]} for arm in args.arms}
    matches = folder / "matches.json"
    recovered = folder / "audited-development.json"
    if matches.exists() or recovered.exists():
        raise FileExistsError("Keep the original or previous audited report")
    required = {}
    for arm, rows in records.items():
        for root, row in rows.items():
            for rival in args.opponents:
                path = folder / "batches" / f"{root}-{rival}-{arm}.json"
                required[path.name] = path
                games = read(path)["games"]
                if len(games) != 2 or {game["actor"] for game in games} != {"p1", "p2"}:
                    raise ValueError(f"Incomplete pair in {path}")
                row[rival] = games
    if set(required) != {file.name for file in (folder / "batches").glob("*.json")}:
        raise ValueError("Unexpected extra pair batches")
    report = {arm: {rival: summarize([row[rival] for row in rows.values()]) for rival in args.opponents}
              for arm, rows in records.items()}
    for arm, rivals in report.items():
        quicksilver80.print_report(rivals)
        if arm != "frozen":
            for rival in rivals:
                rivals[rival]["gain"] = paired_gain(records[arm], records["frozen"], rival)
    save(recovered, {"pools": registration["pools"], "report": report, "records": records,
                     "source_audit": {"stage": "development", "registered_inputs_verified": True,
                                      "added_unreferenced_console_files": sorted(added),
                                      "batch_sha256": {name: sha256(path.read_bytes()).hexdigest()
                                                        for name, path in required.items()}}})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--fixtures", type=Path, required=True)
    cli.add_argument("--scout-net", type=Path, required=True)
    args = cli.parse_args()
    audit(args.study, args.fixtures, args.scout_net)


if __name__ == "__main__":
    main()
