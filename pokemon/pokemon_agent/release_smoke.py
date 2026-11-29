"""Exercise the full Testing entry locally with real Jev and Flash decisions."""

import argparse
import json
from pathlib import Path
from random import Random
import sys
from time import monotonic

from dotenv import load_dotenv

from .game import BATTLE, DRAFT, GAME_TYPE, PREVIEW, make_decision
from .policy import heuristic
from .release_assets import PROJECT
from .release_live import check_assets
from .research_ai85.providers import FLASH, JEV
from .sim import FORMAT, Showdown, _draft


def exercise():
    from altruagent import DecisionContext
    from .console_worker import full

    assets = check_assets()
    # The translator imports Ace Trainer's agent.pokemon, while GameState uses the installed SDK.
    sys.path.insert(0, str(assets / "fixtures/ace-trainer"))
    try:
        from sim.translate import _action, _new_state, battle_state, preview_state
    finally:
        sys.path.pop(0)

    context = DecisionContext("local-full-release", None, GAME_TYPE, "p1", 0)
    cards = json.loads((assets / "data/historical_cards.json").read_text(encoding="utf-8"))
    pool = Random(314161).sample(cards, 18)
    agent = full()
    took = {DRAFT: [], PREVIEW: [], BATTLE: []}
    providers = {}
    counts = {}

    def choose(state, expected=None):
        started = monotonic()
        action = agent.choose_action(state, context)
        took[state.phase].append(round(monotonic() - started, 3))
        if agent.source.endswith(("timeout_fallback", "worker_error_fallback")):
            raise RuntimeError(f"Unexpected {agent.source} during {state.phase}")
        if expected:
            expected.validate(action)
        for record in agent.last.get("api", ()):
            providers.setdefault(record["model_requested"], []).append(
                {key: record.get(key) for key in ("model", "outcome", "accepted", "changed", "reordered")}
            )
        counts.update(agent.last["counts"])
        return action

    def draft(seat, decision):
        if seat == "p2":
            return heuristic(decision)
        obs = decision.observation
        raw = {"available_cards": obs["cards"], "rosters": {"p1": obs["picked"], "p2": obs["opponent_picked"]},
               "pick_number": obs["pick"]}
        legal = [_action(context.session_id, "draft_pick:" + row["card_id"], "Pick", row, obs["pick"])
                 for row in decision.actions]
        state = _new_state(context.session_id, DRAFT, raw, legal, obs["pick"], actor="p1", position=0)
        return choose(state, decision)

    try:
        with Showdown() as simulator:
            rosters = _draft(pool, "p1", draft)
            reply = simulator.call("start", format=FORMAT, rosters=rosters, seed=[1, 2, 3, 4],
                                   pivot_seat="p1", proxy_seats=["p1"], proposal_seats=["p1"], search_seats=["p1"])
            ours, foe = reply["views"]
            packet = ours["search"]
            request = packet["own_proxy"]["pivot"]["request"]
            snapshot = {"sides": {"p1": {"request": request, "preview_request": request}, "p2": {}},
                        "logs": {"p1": packet["protocol_log"]}}
            our_lineup = choose(preview_state(context.session_id, snapshot, "p1", version=13),
                                make_decision(PREVIEW, ours["raw"], ours["templates"], "p1"))
            simulator.call("choose", seat="p1", action=our_lineup)
            reply = simulator.call("choose", seat="p2", action=heuristic(
                make_decision(PREVIEW, foe["raw"], foe["templates"], "p2")))
            for version in range(14, 24):
                if reply["ended"] or any(row["accepted"] for row in providers.get(FLASH, ())):
                    break
                for view in reply["views"]:
                    seat = view["seat"]
                    local = make_decision(BATTLE, view["raw"], view["templates"], seat)
                    if seat == "p1":
                        pivot = view["pivot"]
                        snapshot = {"sides": {"p1": pivot, "p2": {}}, "logs": {"p1": pivot["protocol_log"]}}
                        action = choose(battle_state(context.session_id, snapshot, seat, version), local)
                    else:
                        action = heuristic(local)
                    reply = simulator.call("choose", seat=seat, action=action)
    finally:
        agent.close()
    summary = {"api": providers, "decisions": {phase: len(times) for phase, times in took.items()},
               "max_seconds": {phase: max(times, default=0) for phase, times in took.items()}, "counts": counts}
    print(json.dumps(summary, ensure_ascii=True))
    return 0 if counts.get("battle", {}).get("searched") and all(
        any(row["accepted"] for row in providers.get(model, ())) for model in (JEV, FLASH)
    ) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=PROJECT / ".env")
    args = parser.parse_args()
    load_dotenv(args.env_file)
    return exercise()


if __name__ == "__main__":
    raise SystemExit(main())
