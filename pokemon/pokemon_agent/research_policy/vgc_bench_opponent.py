"""Play the reviewed VGC-Bench actor through player-view Showdown evidence."""

from collections import Counter

import torch

from ..game import DRAFT, PREVIEW, ident
from ..tactics import tactical
from .vgc_bench_checkpoint import choose_course_action
from .vgc_bench_observation import Observation


class VgcBenchCourse:
    needs_proxy_evidence = True
    needs_own_proposals = True
    needs_preview_request = True

    def __init__(self, actor, source, runtime, profiles, public_cards):
        self.actor = actor
        self.observation = Observation(source, runtime)
        self.profiles = profiles
        self.public_cards = public_cards
        self.metrics = Counter()

    def __call__(self, decision):
        if decision.phase != DRAFT:
            raise ValueError("The BC actor requires player-view evidence after Draft")
        self.metrics[DRAFT] += 1
        return tactical(decision, card_profiles=self.profiles)

    def _predict(self):
        tokens, team, moves = self.observation.encode()
        return self.actor(torch.from_numpy(tokens).unsqueeze(0))[0], team, moves

    def _preview(self, decision):
        chosen = []
        for _ in range(2):
            logits, team, _ = self._predict()
            legal = [i for i in range(len(team)) if i not in chosen]
            for slot in (0, 1):
                index = max(legal, key=lambda i: float(logits[slot, i + 1]))
                legal.remove(index)
                chosen.append(index)
            for i in chosen:
                list(self.observation.battle.team.values())[i]._selected_in_teampreview = True
            self.metrics["preview_network_calls"] += 1
        self.metrics[PREVIEW] += 1
        leads, bring = [team[i] for i in chosen[:2]], {team[i] for i in chosen}
        return next(action for action in decision.actions if set(map(ident, action["bring"])) == bring
                    and list(map(ident, action["leads"])) == leads)

    @torch.inference_mode()
    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase == DRAFT:
            return self(decision)
        packet = evidence["own_proxy"]["pivot"] | {"protocol_log": evidence["protocol_log"]}
        self.observation.update(seat, packet, self.public_cards)
        self.metrics["public_sheet_cards"] = self.observation.sheet_cards
        if decision.phase == PREVIEW:
            return self._preview(decision)
        logits, team, moves = self._predict()
        action = choose_course_action(logits, decision, team, moves)
        self.metrics["network_calls"] += 1
        self.metrics["unknown_vocab_fields"] = self.observation.unknown
        self.metrics["opponent_tokens_total"] += len(self.observation.battle.opponent_team)
        self.metrics["revealed_opponents_total"] += sum(
            mon.revealed for mon in self.observation.battle.opponent_team.values())
        return action
