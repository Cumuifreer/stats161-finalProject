"""Measure an observation alias and audit the public-roster indexing contract."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from ..draft_leaf import CATALOG
from ..draft_league import read, save
from ..game import ident
from ..planning_preview import resolve_species
from .pikapro_parity import WHEEL
from .pikapro_selfplay import PublicRosters, catalog_ids, public_ids


def run(args):
    wheel = args.source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl"
    if sha256(wheel.read_bytes()).hexdigest() != WHEEL:
        raise ValueError("Expected the attested 0.2.0 Windows wheel")
    sys.path.insert(0, str(args.runtime.resolve(strict=True)))
    import pikapro
    from pikapro import rl

    pairs = read(args.teams)["train"]
    original = next(pair for pair in pairs if pair[0].split("]")[0].startswith("Incineroar|") and "PartingShot" in pair[0])
    changed = [original[0].replace("PartingShot", "Taunt", 1), original[1]]
    env = rl.VecEnv("gen9vgc", n=2, threads=1, teams=[original, changed], opponent="external", masks="joint")
    step = env.reset(seed=44)
    preview_alias = np.array_equal(step.obs[0, 0], step.obs[1, 0])
    opening = env.space.encode(pikapro.Choice.team([0, 1, 2, 3]))
    step = env.step(np.full((2, 2), opening))
    valid = {"preview_identical": preview_alias, "turn_one_identical": np.array_equal(step.obs[0, 0], step.obs[1, 0]),
             "turn_one_legal_mask_identical": np.array_equal(step.masks[0, 0], step.masks[1, 0])}

    index = catalog_ids(read(CATALOG))
    pool = pairs[:61]
    engine = rl.VecEnv("gen9vgc", n=32, threads=2, teams=pool, opponent="external", masks="joint", autoreset="same_step")
    adapter = PublicRosters(engine, pool, index, "visible")
    rng = np.random.default_rng(713)
    step = engine.reset(seed=3)
    checked, distinct = 0, set()
    for _ in range(192):
        observation = adapter.attach(step).obs
        for i in np.flatnonzero(step.needs_action.all(-1)):
            if not engine.view(i, 0).teampreview:
                continue
            for seat in (0, 1):
                own = engine.view(i, seat)
                teams = [[resolve_species(ident(mon.species_name), index) for mon in group.values()] for group in
                         (own.team, own.opponent_team)]
                expected = public_ids(index, *teams, "visible")
                if observation[i, seat, -12:].tolist() != expected:
                    raise RuntimeError("A roster token differs from the player's visible draft")
                checked += 1
            distinct.add(int(step.episode[i]) % len(pool))
        step = engine.step(engine.sample_actions(rng))
    save(args.output, {"wheel_sha256": WHEEL, "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
         "alias": {"species": "Incineroar", "original": "Parting Shot", "counterfactual": "Taunt", **valid},
         "public_roster_checks": checked, "distinct_public_drafts": len(distinct),
         "source_teams_sha256": sha256(args.teams.read_bytes()).hexdigest(), "scope": "development diagnostic"})
    print(valid, checked, len(distinct), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "teams", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
