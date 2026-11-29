"""Check closed-set provider calls on fresh public draft and preview decisions."""

import argparse
from pathlib import Path

from ..blind85 import used_pools
from ..combination_preview import preview_snapshot
from ..draft_last_pick import sample_game
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import DRAFT, PREVIEW
from ..planning_preview import diverse_deployments
from ..sim import Showdown, _draft
from ..tactics import tactical_actions
from .providers import FLASH, JEV, KEY_NAMES, PRO, Service, choice, credentials, select_deepseek, select_jev


def run(args, keys):
    cards = read(CATALOG)
    output = args.output
    if output.exists():
        raise ValueError("Use fresh probe pools")
    root = args.seed
    pools = pools_for(cards, [root])
    prior = used_pools(cards)
    registry = Path("../../archive/registry")
    if registry.is_dir():
        prior.update(used_pools(cards, registry))
    if set(pools.values()) & prior:
        raise ValueError("Probe pool already used")
    save(output / "pools.json", {"pools": pools})
    services = {model: Service(model, keys[KEY_NAMES[model]], 1) for model in args.models}
    pool, first, seed = sample_game(cards, root)
    findings = []

    def select(decision, model):
        service = services[model]
        menu = list(tactical_actions(decision))
        menu = diverse_deployments(menu, menu[0], 6) if decision.phase == PREVIEW else menu[:6]
        options = {f"P{i}": action for i, action in enumerate(menu)}
        state = {"phase": decision.phase, "board": decision.observation, "options": options}
        context = ("Choose the best long-term VGC draft addition. Compare speed control, type and role coverage, "
                   "and synergy with selected cards." if decision.phase == DRAFT else
                   "Choose the safest four and lead pair. Consider alternate opposing leads, speed control, "
                   "and reserves that can reverse tempo. Prefer resilient win conditions.")
        if model == JEV:
            answer = select_jev(service, decision.phase, state, {"pick": choice(context, options)}, 7.5).get("pick", {})
            selection = answer.get("choice")
        else:
            result = select_deepseek(service, decision.phase, state, context + ' Return {"id":"P0"}.',
                                     12.0 if model == PRO else 8.0, think=model == PRO)
            selection = result.get("id")
        valid = isinstance(selection, str) and selection in options
        chosen = decision.validate(options[selection] if valid else menu[0])
        findings.append(dict(**service.records[-1], legal_response=valid, default=menu[0], selected=chosen,
                             changed=chosen != menu[0]))
        print(model, service.records[-1]["outcome"], "legal", valid, "changed", chosen != menu[0], flush=True)
        return chosen

    def choose(seat, decision):
        model = {1: JEV, 4: FLASH}.get(decision.observation["pick"])
        if model in services:
            return select(decision, model)
        return tactical_actions(decision)[0]

    try:
        rosters = _draft(pool, first, choose)
        if PRO in services:
            with Showdown() as engine:
                previews = preview_snapshot(rosters, seed, engine)
                select(previews[first], PRO)
    finally:
        for service in services.values():
            service.close()
        save(output / "decisions.json", {"records": findings})
    return len(findings) == len(services) and all(row["legal_response"] for row in findings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report configuration without API calls or output files")
    parser.add_argument("--models", nargs="+", choices=KEY_NAMES, default=list(KEY_NAMES))
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--seed", type=int, default=40570011)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/research-ai85/provider-probe"))
    args = parser.parse_args()
    if len(args.models) != len(set(args.models)):
        parser.error("Select each model at most once")
    names = tuple(dict.fromkeys(KEY_NAMES[model] for model in args.models))
    try:
        keys, sources = credentials(names, args.env_file)
        for name in names:
            print(f"{name}: {sources.get(name, 'missing')}", flush=True)
        if len(keys) != len(names):
            parser.error("Configure the missing keys in the process environment or --env-file")
        return 0 if args.check or run(args, keys) else 1
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
