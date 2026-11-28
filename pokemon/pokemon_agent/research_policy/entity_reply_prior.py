"""Project a learned opponent prior from each public Showdown hypothesis."""

from contextlib import contextmanager
from functools import lru_cache
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from ..game import ident
from ..search import _key
from ..sim import FORMAT
from .pikapro_matches import agrees, choice_key, export_team
from .pikapro_parity import choice_text
from .pikapro_search_study import load_runtime


EXPERT = "public-entity"
PRIOR_SHARE = .18
TEMPERATURE = 1.35
MAX_DECODED = 16
MIN_MAPPED_MASS = .60
TIME_RESERVE = .12


class PublicEntityReplies:
    def __init__(self, checkpoint, source, runtime, catalog_path, cards):
        self.rl, [(self.model, self.allowed, mode, typing)] = load_runtime(checkpoint, source, runtime, catalog_path)
        if mode != "legacy" or typing != "legacy" or self.model.action_context is not None:
            raise ValueError("The public opponent prior requires the basic native observation")
        self.cards = {ident(card["species"]): card for card in cards}
        self.team = lru_cache(maxsize=8)(self.export_roster)

    def export_roster(self, roster):
        return export_team([self.cards[name] for name in roster])

    @torch.inference_mode()
    def forecast(self, enemy, foe, roster, view, public_lines):
        if any(line.startswith("|request|") for line in public_lines):
            raise ValueError("The hypothesis requires a public-only protocol")
        request = view["pivot"]["request"]
        if request.get("forceSwitch") or request.get("wait"):
            return {}, 0.
        session = self.rl.ChannelSession(FORMAT, masks="joint", username=foe, hp="percent",
                                         team=self.team(tuple(roster)))
        session.feed_many(public_lines)
        request_line = "|request|" + json.dumps(request, separators=(",", ":"))
        session.feed(request_line)
        if not session.needs_action:
            return {}, 0.
        legal = np.flatnonzero(session.mask[self.allowed])
        if len(legal) < 2:
            return {}, 0.

        menu = {}
        for action in enemy.actions:
            key = choice_key(choice_text(request, action))
            menu.setdefault(key, []).append(_key(action))
        logits, _ = self.model(torch.as_tensor(session.obs))
        probabilities = (logits[legal] / TEMPERATURE).softmax(0)
        values, indices = probabilities.topk(min(MAX_DECODED, len(legal)))
        projected = {}
        for score, index in zip(values.tolist(), indices.tolist(), strict=True):
            # Decoding marks a channel request answered. Reopen the same
            # hypothetical request without adding any event or advancing a turn.
            if not session.needs_action:
                session.feed(request_line)
            native_action = choice_key(session.choice([int(self.allowed[legal[index]])]))
            matches = menu.get(native_action)
            if matches is None:
                matches = [action for key, actions in menu.items() if agrees(native_action, key)
                           for action in actions]
            if len(matches) == 1 and score > 0:
                action = matches[0]
                projected[action] = projected.get(action, 0.) + score
        mass = sum(projected.values())
        if mass < MIN_MAPPED_MASS:
            return {}, mass
        return {action: score / mass for action, score in projected.items()}, mass


@contextmanager
def attach(battle, policy):
    original = battle._supplemental_replies

    def supplemental(enemy, foe, rosters, view, evidence, deadline):
        previous = original(enemy, foe, rosters, view, evidence, deadline)
        start = perf_counter()
        if len(enemy.actions) < 4 or start + TIME_RESERVE >= deadline:
            return previous
        battle.counts["entity_reply_calls"] += 1
        try:
            probabilities, mass = policy.forecast(enemy, foe, rosters[foe], view, evidence["protocol_log"])
        except (ValueError, KeyError, RuntimeError, IndexError, StopIteration):
            battle.counts["entity_reply_projection_errors"] += 1
            return previous
        finally:
            battle.counts["entity_reply_us"] += round((perf_counter() - start) * 1e6)
        battle.counts["entity_reply_mass_basis_points"] += round(mass * 10_000)
        if not probabilities or perf_counter() + .10 >= deadline:
            return previous
        if EXPERT not in battle.expert_prior:
            battle.expert_prior = {name: weight * (1 - PRIOR_SHARE) for name, weight in battle.expert_prior.items()}
            battle.expert_prior[EXPERT] = PRIOR_SHARE
        battle.counts["entity_reply_applied"] += 1
        return previous | {EXPERT: probabilities}

    with (patch.object(battle, "_supplemental_replies", supplemental),
          patch.object(battle, "expert_prior", battle.expert_prior)):
        yield
