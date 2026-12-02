"""Isolated CPU runtime for the 82.23% champion with its evaluated advisers."""

from contextlib import ExitStack
from pathlib import Path
from types import FunctionType
from unittest.mock import patch
import json
import os
import sys

from . import wide85
from .action_scout85 import ActionScout85
from .battle_league import configure_torch
from .battle_validity import spent_fake_out_slots
from .chatgpt_oauth import MODEL as GPT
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
    stack.enter_context(patch.object(wide85.WideSearch85, "_plan", archived_plan(assets / "planner/wide85.py")))
    return candidate, indexed


class Runtime:
    def __init__(self, stack, assets):
        self.candidate, self.indexed = make_candidate(stack, assets)
        self.stack = stack
        self.services = {}
        self.preview = None
        self.selected = None
        self.battle_model = FLASH

    def restore(self, state, limits, *, battle_model=FLASH):
        self.battle_model = battle_model
        draft, preview, selected, metadata = (state.get(key) for key in ("draft", "preview", "selected", "metadata"))
        prior = self.candidate.preview.lead_prior
        if draft:
            prior.observe(Decision.from_snapshot(draft))
        if preview:
            self.preview, self.selected = Decision.from_snapshot(preview), selected
            self.candidate.battle.observe_preview(self.preview, selected)
            self.candidate.battle.opening_forecast = (metadata or {}).get("forecast", ())
            self.candidate.battle.observe_style((metadata or {}).get("agreement"))
        for model in (JEV, battle_model):
            if limits[model]:
                if model == GPT:
                    from .chatgpt_adviser import ChatGPTAdviser

                    service = ChatGPTAdviser(limits[model])
                else:
                    service = Service(model, os.environ[KEY_NAMES[model]], limits[model])
                self.stack.callback(service.close)
                self.services[model] = service
        if JEV in self.services:
            self.stack.enter_context(observe_opposition(self.services[JEV], prior, self.candidate.preview.counts))
        if battle_model in self.services:
            counter = "chatgpt_chosen_change" if battle_model == GPT else "deepseek_chosen_change"
            for review in review_battle(self.services[battle_model], self.candidate.battle, last_turn=None,
                                        change_counter=counter):
                self.stack.enter_context(review)

    def choose(self, decision, raw, templates, seat):
        offsets = {model: len(service.records) for model, service in self.services.items()}
        planner = self.candidate.battle
        searched = planner.counts["searched"]
        metadata = None
        if decision.phase == BATTLE:
            previous = planner.counts.copy()
            evidence = battle_evidence(raw, templates, seat, self.preview, self.selected, self.indexed)
            slots = spent_fake_out_slots(decision, seat, (evidence or {}).get("events", ()))
            planner.decision_path = {"review": "not requested", "spent_fake_out_slots": slots}
            if self.battle_model != FLASH:
                planner.decision_path["review_model"] = self.battle_model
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
        counts = {"battle": dict(planner.counts), "preview": dict(self.candidate.preview.counts),
                  "draft": dict(self.candidate.draft.counts)}
        output = {"action": decision.validate(action), "source": source, "api": records, "metadata": metadata,
                  "counts": counts}
        if decision.phase == BATTLE:
            planner.decision_path.setdefault("search_action", action)
            delta = planner.counts - previous
            if not ran:
                if len(decision.actions) == 1:
                    planner.decision_path["search_reason"] = "only legal action"
                elif evidence and evidence["force_switch"]:
                    planner.decision_path["search_reason"] = "forced replacement"
                elif evidence is None:
                    planner.decision_path["search_reason"] = "missing public evidence"
                elif delta["clock_fallback"]:
                    planner.decision_path["search_reason"] = "insufficient search time"
                elif delta["no_completed_world"]:
                    planner.decision_path["search_reason"] = "no completed search world"
            output["decision_path"] = planner.decision_path
            output["battle_notes"] = {name: count for name, count in delta.items()
                                      if name.startswith(("prepare_", "evaluate_")) or name in (
                                          "legal_mask_mismatch", "no_completed_world", "wide_screen_failed",
                                          "confirmation_fallback", "empty_rebuilt_menu")}
            if evidence is None:
                output["battle_notes"]["missing_public_evidence"] = 1
        return output


def main():
    protocol, sys.stdout = sys.stdout, sys.stderr
    with ExitStack() as stack:
        runtime = Runtime(stack, Path(sys.argv[1]))
        print('{"ready":true}', file=protocol, flush=True)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if "restore" in request:
                    runtime.restore(request["restore"], request["limits"], battle_model=request.get("battle_model", FLASH))
                decision = Decision.from_snapshot(request["decision"])
                output = runtime.choose(decision, request.get("raw", {}), request.get("templates", []), request["seat"])
            except Exception as error:
                output = {"error": type(error).__name__}
            print(json.dumps(output, ensure_ascii=True), file=protocol, flush=True)


if __name__ == "__main__":
    main()
