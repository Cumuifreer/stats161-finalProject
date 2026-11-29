"""Let DeepSeek draft a robust deployment plan, then subject it to normal Preview rollouts."""

import argparse
from functools import partial
from hashlib import sha256
from os import getenv
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from .. import lab85, preview85
from ..combination_preview import signature
from ..game import PREVIEW
from ..planning_preview import diverse_deployments
from ..tactics import tactical_actions
from . import study
from .providers import Service, select_deepseek


EVALUATE, SNAPSHOT = study.evaluate_arm, study.snapshot


def evaluate(root, cards, rival, args, arm, spec, *, nominate=False):
    if arm == "frozen":
        return EVALUATE(root, cards, rival, args, arm, spec)
    if arm != "deepseek":
        raise ValueError("The plan study compares only frozen and deepseek")
    play, neural_rank = lab85.play, preview85.neural_rank

    def observed(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate):
        service = Service(args.deepseek, getenv("DEEPSEEK_API_KEY"), limit=1)
        proposal = None
        started = None
        prior = candidate.preview.lead_prior
        scenarios = prior.scenarios

        def clocked(*values):
            nonlocal started
            started = perf_counter()
            return scenarios(*values)

        def rank(decision, replies, space, net):
            nonlocal proposal
            ranked = neural_rank(decision, replies, space, net)
            tactical = tactical_actions(decision)
            baseline = signature(ranked[0])
            alternatives = diverse_deployments(tactical, tactical[0], 18 if nominate else 12)
            model_signatures = {signature(action) for action in ranked[:7]}
            diverse = [action for action in alternatives if signature(action) not in model_signatures][:5]
            options = diverse if nominate else [ranked[0], *diverse]
            left = (decision.seconds_left or 85.) - (perf_counter() - started) if started is not None else 0.
            timeout = min(7., left - 16.)
            if len(options) < 3 or timeout < 2.0:
                return ranked
            legal = {str(index): option for index, option in enumerate(options)}
            state = {"rosters": decision.observation, "possible_opponent_lineups": replies[:5],
                     "our_lineups": legal}
            task = (
                "Select the most robust complete four-Pokemon plan. For the chosen option, identify the "
                "win condition, preferred speed regime, one opposing opening to respect, and the role of a reserve "
                "in recovering from that opening. Assess all supported opposing openings. Option 0 is a learned "
                'default. Propose another only for a resilient plan. Return {"id":"0","plan":"short rationale"}.'
            )
            if nominate:
                state["reference"] = ranked[0]
                task = (
                    "Nominate one legal alternative plan for independent simulation. Compare against the reference "
                    "and look for a speed-control, redirection or reserve-switch hedge against the most dangerous "
                    'credible opening. The reference stays in the search. Return {"id":"0","plan":"short rationale"}.'
                )
            answer = select_deepseek(service, PREVIEW, state, task, timeout)
            valid = isinstance(answer.get("id"), str) and answer["id"] in legal
            proposal = decision.validate(legal[answer["id"]]) if valid else None
            new = proposal is not None and signature(proposal) != baseline
            service.records[-1].update(accepted=valid, proposed_alternate=new)
            return [proposal, *(action for action in ranked if signature(action) != signature(proposal))] if new else ranked

        try:
            with patch.object(prior, "scenarios", clocked), patch.object(preview85, "neural_rank", rank):
                result = play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate)
            if service.records:
                last = service.records[-1]
                last["adopted"] = bool(last.get("proposed_alternate") and
                                       signature(proposal) == signature(result["lineups"][seat]))
            return result, service.records
        finally:
            service.close()

    telemetry = []

    def recorded(*settings):
        game, calls = observed(*settings)
        telemetry.append(calls)
        return game

    with patch.object(lab85, "play", recorded):
        results, cpu = EVALUATE(root, cards, rival, args, "frozen", spec)
    for game, calls in zip(results, telemetry, strict=True):
        game["candidate_api"] = calls
    return results, cpu


def snapshot(*params, nominate=False):
    return SNAPSHOT(*params) | {"deepseek_mode": "one four-and-lead plan proposed for Showdown review",
                                "nominate_alternative": nominate,
                                "plan_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--nominate-alternative", action="store_true")
    options, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    with patch.object(study, "evaluate_arm", partial(evaluate, nominate=options.nominate_alternative)), \
            patch.object(study, "snapshot", partial(snapshot, nominate=options.nominate_alternative)):
        study.main()
