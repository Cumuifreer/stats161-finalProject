"""Isolated CPU runtime for the 82.23% champion with its evaluated advisers."""

from contextlib import ExitStack
from pathlib import Path
from types import FunctionType
from unittest.mock import patch
import json
import os
import sys

from . import draft_llm, guards, preview_llm, wide85
from .action_scout85 import ActionScout85
from .battle_league import configure_torch
from .combination_space import CardSpace
from .deep_opening85 import DeepLeadPrior
from .draft_coverage import Coverage
from .draft_league import read
from .game import BATTLE, PREVIEW, Decision
from .lab85 import BASE, OpeningChallenger
from .lead85 import LeadPrior
from .lineup import index_cards
from .matchup_preview import MatchupPreview
from .planning_bench import configure_worker
from .preview85 import Preview85, PreviewWorker
from .preview_review85 import FullPreviewReview
from .release_evidence import battle_evidence
from .reply_learning import LearnedReplies
from .reply_lineup import ReplyLineup
from .research80.forecast import EnsembleLeadPrior, MonteCarloLineups
from .research80.scouting.battle import RolloutScout
from .research80.scouting.replies import ForecastReplies80
from .research_ai85.providers import FLASH, JEV, KEY_NAMES, Service
from .research_ai85.study import observe_opposition, review_battle
from .research_learn80.draft_matches import learned_draft
from .search85 import HypotheticalReplies
from .sim import Showdown


def archived_plan(path):
    namespace = {"__name__": wide85.__name__, "__package__": wide85.__package__}
    exec(compile(path.read_bytes(), str(path), "exec"), namespace)
    original = namespace["WideSearch85"]._plan
    current = wide85.WideSearch85._plan
    if original.__code__.co_freevars != ("__class__",) or current.__code__.co_freevars != ("__class__",):
        raise ValueError("The frozen planner has an incompatible base class")
    return FunctionType(original.__code__, namespace, original.__name__, closure=current.__closure__)


def make_candidate(stack, assets):
    configure_torch()
    cards = read(assets / "data/historical_cards.json")
    checkpoints = assets / "checkpoints"
    ace = assets / "fixtures/ace-trainer"
    quicksilver = assets / "fixtures/quicksilver"
    indexed = index_cards(cards)
    experiment = Coverage(stack, cards, root=assets)
    profiles = experiment.profiles
    worker = stack.enter_context(Showdown(public_search=True))
    models = checkpoints / "public-planning-v1"
    configure_worker(worker, cards, models / "value-v2.json")
    learned = LearnedReplies(models / "reply", profiles)
    lineup = ReplyLineup(models / "lineup-belief.json", cards, profiles)
    proxy = HypotheticalReplies(stack, ace, indexed)
    preview_worker = stack.enter_context(PreviewWorker())
    configure_worker(preview_worker, cards, models / "value-v2.json")
    matchup = stack.enter_context(MatchupPreview(ace, indexed, budget=1.2))
    specialist = stack.enter_context(MatchupPreview(ace, indexed, budget=19.9))
    forecaster = stack.enter_context(MonteCarloLineups(quicksilver, indexed, budget=12.))
    reply_scout = stack.enter_context(RolloutScout(quicksilver, ace, indexed))
    prior = LeadPrior(checkpoints / "research80/lead-ensemble-v2.json", cards, profiles)
    lead = EnsembleLeadPrior(DeepLeadPrior(prior, specialist), forecaster)
    scout = ActionScout85(checkpoints / "research85/actions-v1", cards, profiles)
    reviewer = FullPreviewReview(stack.enter_context(Showdown()), proxy.models, indexed, profiles)
    draft = learned_draft(cards, checkpoints / "research-learn80/preview-outcome-v1")
    candidate = OpeningChallenger(experiment, indexed, worker, BASE, learned, proxy=proxy, lineup_model=lineup)
    candidate.draft = draft(experiment, review_picks=(2, 4, 6, 8))
    candidate.preview = Preview85(candidate.preview, preview_worker, matchup, indexed,
                                  (CardSpace(cards), candidate.draft.value.model), reviewer, lead)
    candidate.battle = ForecastReplies80(profiles, worker, learned=learned, proxy=proxy, lineup_model=lineup,
                                        reply_scout=reply_scout, scout=scout, **(BASE | {"move_budget": 4.6}))
    candidate.planning_counts = candidate.battle.counts
    # v14: optional extra rollout seeds (POKEMON_SEEDS); a no-op when the variable is unset.
    planner = candidate.battle
    stack.enter_context(patch.object(planner, "_score", guards.SeedScorer(planner._score, planner.counts)))
    stack.enter_context(patch.object(wide85.WideSearch85, "_plan", archived_plan(assets / "planner/wide85.py")))
    return candidate, indexed


class Runtime:
    def __init__(self, stack, assets):
        self.candidate, self.indexed = make_candidate(stack, assets)
        self.stack = stack
        self.services = {}
        self.preview = None
        self.selected = None

    def restore(self, state, limits):
        draft, preview, selected, metadata = (state.get(key) for key in ("draft", "preview", "selected", "metadata"))
        prior = self.candidate.preview.lead_prior
        if draft:
            prior.observe(Decision.from_snapshot(draft))
        if preview:
            self.preview, self.selected = Decision.from_snapshot(preview), selected
            self.candidate.battle.observe_preview(self.preview, selected)
            self.candidate.battle.opening_forecast = (metadata or {}).get("forecast", ())
            self.candidate.battle.observe_style((metadata or {}).get("agreement"))
        for model in (JEV, FLASH):
            if limits[model]:
                service = Service(model, os.environ[KEY_NAMES[model]], limits[model])
                self.stack.callback(service.close)
                self.services[model] = service
        if JEV in self.services:
            self.stack.enter_context(observe_opposition(self.services[JEV], prior, self.candidate.preview.counts))
        if FLASH in self.services:
            for review in review_battle(self.services[FLASH], self.candidate.battle, last_turn=None):
                self.stack.enter_context(review)
            mode = os.environ.get("POKEMON_PREVIEW_LLM", "").strip().lower()
            preview = self.candidate.preview
            if (mode in preview_llm.MODES and getattr(preview, "reviewer", None) is not None
                    and not isinstance(preview.reviewer, preview_llm.PreviewAdvisor)):
                advisor = preview_llm.PreviewAdvisor(preview.reviewer, self.services[FLASH], preview, mode)
                self.stack.enter_context(patch.object(preview, "reviewer", advisor))
            draft_mode = os.environ.get(draft_llm.ENV, "").strip().lower()
            if draft_mode in draft_llm.MODES and not isinstance(self.candidate.draft, draft_llm.DraftAdvisor):
                drafter = draft_llm.DraftAdvisor(self.candidate.draft, self.services[FLASH], draft_mode)
                self.stack.enter_context(patch.object(self.candidate, "draft", drafter))

    def choose(self, decision, raw, templates, seat):
        offsets = {model: len(service.records) for model, service in self.services.items()}
        planner = self.candidate.battle
        searched = planner.counts["searched"]
        guarded = planner.counts["guard_replaced"]
        situational = planner.counts["situational_chosen"]
        extended = planner.counts["budget_extended"]
        metadata = None
        if decision.phase == BATTLE:
            evidence = battle_evidence(raw, templates, seat, self.preview, self.selected, self.indexed)
            action = self.candidate.choose_with_public_history(decision, seat, evidence)
            ran = planner.counts["searched"] > searched
            source = "showdown" if ran else "joint"
        else:
            action = self.candidate(decision)
            source = "learned_draft"
            if decision.phase == PREVIEW:
                self.preview, self.selected = decision, action
                metadata = {"forecast": self.candidate.preview.opposition_forecast,
                            "agreement": self.candidate.preview.lead_prior.agreement}
                source = "showdown_preview"
        records = [row for model, service in self.services.items() for row in service.records[offsets[model]:]]
        accepted = [row["model_requested"] for row in records if row.get("accepted")]
        if accepted:
            source += "+" + "+".join(accepted)
        if planner.counts["guard_replaced"] > guarded:
            source += "+guard"
        if planner.counts["situational_chosen"] > situational:
            source += "+situational"
        if planner.counts["budget_extended"] > extended:
            source += "+long"
        counts = {"battle": dict(planner.counts), "preview": dict(self.candidate.preview.counts),
                  "draft": dict(self.candidate.draft.counts)}
        return {"action": decision.validate(action), "source": source, "api": records, "metadata": metadata,
                "counts": counts}


def main():
    protocol, sys.stdout = sys.stdout, sys.stderr
    with ExitStack() as stack:
        runtime = Runtime(stack, Path(sys.argv[1]))
        print('{"ready":true}', file=protocol, flush=True)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if "restore" in request:
                    runtime.restore(request["restore"], request["limits"])
                decision = Decision.from_snapshot(request["decision"])
                output = runtime.choose(decision, request.get("raw", {}), request.get("templates", []), request["seat"])
            except Exception as error:
                output = {"error": type(error).__name__}
            print(json.dumps(output, ensure_ascii=True), file=protocol, flush=True)


if __name__ == "__main__":
    main()
