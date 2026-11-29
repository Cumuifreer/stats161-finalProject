"""Measure ordered lead and team coverage before allocating rollout budget."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from ..draft_league import read, save
from ..game import ident
from ..sim import SEATS


def key(action):
    return frozenset(map(ident, action["bring"])), tuple(map(ident, action["leads"]))


def menu(forecast):
    ordered = list(dict.fromkeys(key(action) for action, _ in forecast))
    squads = {}
    for lineup in ordered:
        squads.setdefault(lineup[0], lineup)
    # Fill more than one order for a likely quartet after reserving four distinct matchups.
    balanced = list(dict.fromkeys([*list(squads.values())[:4], *ordered]))
    return {"four_distinct": list(squads.values())[:4], "four_ordered": ordered[:4],
            "six_balanced": balanced[:6], "all": ordered}


def report(path):
    counts = defaultdict(Counter)
    for rivals in read(path)["records"]["frozen"].values():
        for rival, games in rivals.items():
            for game in games:
                actor = game["actor"]
                foe = next(seat for seat in SEATS if seat != actor)
                brought, leads = key(game["lineups"][foe])
                for name, hypotheses in menu(game["public_preview_forecast"]).items():
                    for group in (rival, "all"):
                        row = counts[group]
                        row.update({"games": name == "all", name + "_hypotheses": len(hypotheses),
                                    name + "_brought": any(bring == brought for bring, _ in hypotheses),
                                    name + "_leads": any(order == leads for _, order in hypotheses),
                                    name + "_both": (brought, leads) in hypotheses})
    return {rival: dict(count) for rival, count in counts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, {path.parent.name: report(path) for path in args.reference})
