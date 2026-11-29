"""Evaluate published CHOMP Preview through an isolated Gen 9 damage adapter."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import numpy as np

from ..blind85 import used_pools
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import PREVIEW, ident
from ..joint import JointPolicy
from ..planning_preview import resolve_species
from ..sim import SEATS, Showdown, fingerprint, play_game
from ..tactics import load_card_profiles
from . import abra_opponent


COMMIT = "cc54b902730bc4993c9965f607d1d37c7b74a665"
BRIDGE = Path(__file__).with_name("abra_chomp_worker.cjs")
PINNED = {
    "LICENSE": "a725c2f7abd076ad37379065301b84b4bed24149c692b50781c4f8fb08c57fc7",
    "solver/chomp/options.js": "c7d0fe450753adc4cb16bb53bd1797b6128584f9cdb1eab4a0ceb6b55d266507",
    "solver/chomp/v1/chomp1.js": "556fc977512d34b0446daca86057c57d762e2fb5f0caf88420d5a8abef374e59",
    "solver/chomp/v1/scorer.js": "1a1132a048a8fa6c5f91c56c07bee89b5ed1f65f97213e8cbf3e3c58af346153",
    "solver/chomp/v1/features.js": "f99c48518643b7fab439f997f81cc42f5dfa49012d2266bd181178028f2bfec4",
    "solver/chomp/v1/model/chomp1.json": "7dfc0d81b0b1f9a3086d74fd43306cac936436864272c2c6564a86cfa1be9379",
    "solver/slowking/matrix.js": "10fc4e8e65713efa5c585a148bb93a610db0e3c42e177bbac1e0801b55762a79",
}
ADAPTERS = {
    "solver/human/dex.js": '"use strict";\nmodule.exports = {D: globalThis.courseChompDex};\n',
    "solver/arena/teams.js": '"use strict";\nmodule.exports = {buildBody: (engine, row) => engine.buildBody(row)};\n',
}
ARMS = ("doduo", "chomp-doduo")


def reviewed_files(source, runtime):
    if runtime.exists():
        raise ValueError("Use a fresh CHOMP runtime")
    files = {}
    for name, expected in PINNED.items():
        data = (source / name).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Unreviewed CHOMP file: {name}")
        files[name] = data
    files.update({name: stub.encode() for name, stub in ADAPTERS.items()})
    for name, data in files.items():
        target = runtime / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    return {name: sha256(data).hexdigest() for name, data in files.items()}


class ChompCourse(abra_opponent.AbraCourse):
    """Preserve native DODUO Battle and supply the transferred Preview solver only."""

    def __init__(self, engine, parser_source, parser_runtime, cards, profiles, preview):
        super().__init__(engine, parser_source, parser_runtime, cards, profiles)
        self.preview = preview
        self.preview_record = {}

    def __call__(self, decision):
        baseline = super().__call__(decision)
        if decision.phase != PREVIEW:
            return baseline
        own, foe = [[resolve_species(mon["species"], self.catalog) for mon in decision.observation[key]]
                    for key in ("team", "opponent_team")]
        if any(name not in self.catalog for name in own + foe):
            self.metrics["chomp_unknown_card"] += 1
            return baseline
        draw = Random(fingerprint(["chomp-v1-course-preview", own, foe])).random()
        result = self.preview.rank({"own": [self.catalog[name] for name in own],
                                    "foe": [self.catalog[name] for name in foe], "draw": draw}, "p1", [], 4.5)
        self.preview_record = result
        order = result.get("order", [])
        if len(order) != 4 or any(type(index) is not int or not 0 <= index < len(own) for index in order) or len(set(order)) != 4:
            self.metrics["chomp_failure"] += 1
            return baseline
        selected = [own[index] for index in order]
        action = next((choice for choice in decision.actions if choice["leads"] == selected[:2]
                       and set(choice["bring"]) == set(selected)), None)
        if action is None:
            self.metrics["chomp_projection_failure"] += 1
            return baseline
        self.metrics["chomp_played"] += 1
        self.metrics["chomp_changed"] += action != baseline
        return action


def run(args):
    cards = read(CATALOG)
    roots = range(args.seed, args.seed + args.pools)
    pools = pools_for(cards, roots)
    if args.output.exists() or len(set(pools.values())) != args.pools or any(
        not used_pools(cards, workspace).isdisjoint(pools.values()) for workspace in (Path("."), *args.prior_workspace)
    ):
        raise ValueError("Use independent development pools and a fresh output directory")
    sources = abra_opponent.fingerprints(args.battle_source, args.parser_source, args.parser_runtime)
    runtime = (args.output / "runtime").resolve()
    assets = reviewed_files(args.source, runtime)
    save(args.output / "registration.json", {"pools": pools, "ABRA": sources, "CHOMP": assets, "commit": COMMIT,
         "adapter": {p.name: sha256(p.read_bytes()).hexdigest() for p in (BRIDGE, Path(__file__))},
         "lineage": "ABRA", "scope": "same code family ablation against course Joint",
         "native_components": "published CHOMP v1 feature transforms, weights and LP; published DODUO Battle",
         "adapted_components": "course Draft and neutral Showdown Reg I move/HP/speed facts", "api_calls": 0})
    profiles = load_card_profiles(cards, with_sets=True)
    games = {arm: [] for arm in ARMS}
    start = perf_counter()
    with (Showdown() as showdown, abra_opponent.AbraEngine(args.battle_source) as battle,
          abra_opponent.AbraEngine(runtime, BRIDGE) as preview):
        for root in roots:
            for arm in ARMS:
                pair = []
                for seat in SEATS:
                    params = (battle, args.parser_source, args.parser_runtime, cards, profiles)
                    agent = ChompCourse(*params, preview) if arm == "chomp-doduo" else abra_opponent.AbraCourse(*params)
                    policies = {name: agent if name == seat else JointPolicy(profiles) for name in SEATS}
                    clocks = defaultdict(list)
                    winner = play_game(showdown, cards, policies, root, clocks)
                    pair.append({"actor": seat, "winner": winner, "metrics": dict(agent.metrics), "clocks": dict(clocks),
                                 "preview": getattr(agent, "preview_record", None)})
                games[arm].append(pair)
                save(args.output / "batches" / f"{root}-{arm}.json", pair)
    if any(sha256((runtime / name).read_bytes()).hexdigest() != expected for name, expected in assets.items()):
        raise RuntimeError("Reviewed CHOMP runtime changed")
    output = {}
    for arm, batches in games.items():
        wins = [sum(row["winner"] == row["actor"] for row in pair) * .5 for pair in batches]
        usage = Counter()
        times = []
        faults = 0
        for pair in batches:
            for row in pair:
                usage.update(row["metrics"])
                times.extend(ms for phase, ms, _ in row["clocks"][row["actor"]] if phase == PREVIEW)
                faults += sum(event is not None for clock in row["clocks"].values() for _, _, event in clock)
        output[arm] = {"wins": int(2 * sum(wins)), "games": 2 * len(wins), "paired_95": mean_ci(wins),
                       "win_rate": mean(wins), "clock_failures": faults, "usage": dict(usage),
                       "preview_p95_ms": float(np.quantile(times, .95))}
    delta = [sum(row["winner"] == row["actor"] for row in after) * .5 -
             sum(row["winner"] == row["actor"] for row in before) * .5
             for before, after in zip(*games.values(), strict=True)]
    save(args.output / "report.json", {"report": output, "delta": mean(delta), "delta_paired_95": mean_ci(delta),
         "wall_seconds": perf_counter() - start, "pools": pools})
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "battle-source", "parser-source", "parser-runtime", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prior-workspace", action="append", default=[], type=Path)
    parser.add_argument("--pools", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    if args.pools < 1:
        parser.error("Provide a positive pool count")
    run(args)
