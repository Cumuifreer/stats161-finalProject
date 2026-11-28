"""Validate the preregistered full-match ablation for crossed finalist heads."""

import argparse
from pathlib import Path

from ..draft_league import read, save
from ..sim import fingerprint
from .battle_finalist_audit import aggregate, judge
from .terminal_gate_audit import digest


def audit(args):
    plan = read(args.design)
    folder = Path(__file__).parent
    if any(digest(folder / name) != checksum for name, checksum in plan["method_sha256"].items()):
        raise ValueError("A prespecified study method changed")
    if any(digest(Path(path) / "registration.json") != checksum for path, checksum in plan["training_panels"].items()):
        raise ValueError("A prespecified source panel changed")
    design = {"arms": plan["fixed_setup_arms"], "groups": {}}
    sections = {}
    main = []
    for run in plan["fixed_setup"]:
        path = args.results / run["dir"]
        registration = read(path / "registration.json")
        if run["pools"] != registration["pools"]:
            raise ValueError("Complete-match pools differ from the preregistration")
        if "head_sha256" in plan:
            files = registration["frozen"]["battle_finalists"]["files"]
            registered_heads = {sha for name, sha in files.items() if Path(name).name == "head.pt"}
            for arm, checksum in plan["head_sha256"].items():
                if checksum not in registered_heads:
                    raise ValueError(f"The prespecified {arm} head changed")
        group = {"opponents": run["opponents"], "seed": int(next(iter(run["pools"]))), "pairs": len(run["pools"]),
                 "pool_order_sha256": fingerprint(list(run["pools"].values()))}
        design["groups"][path.name] = group
        sections[path.name] = judge(path, design)
        if len(run["opponents"]) > 1:
            main.append(path)
    save(args.output, {"scope": "matched-opening complete development games", "cohorts": sections,
         "aggregate": aggregate(main, design["arms"]), "study_sha256": digest(args.design), "api_attempts": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "results", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    audit(parser.parse_args())
