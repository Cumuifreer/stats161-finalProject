"""LLM review of team preview: DeepSeek picks among the simulator's near-best lineups.

Enabled with POKEMON_PREVIEW_LLM=think (DeepSeek thinking mode) or =fast (no thinking).
Unset, the shipped preview behaviour is unchanged. The simulator still generates and scores
every candidate; the LLM only chooses among the top few, so it can never pick an unscored line.
"""

import json
import re
from time import perf_counter

from .game import PREVIEW

MODES = {"think", "fast"}
MARGIN = 0.10          # candidates must score within this much of the simulator's pick
MAX_CANDIDATES = 4
EXTRA_SECONDS = 4.0    # time allowed past the reviewer deadline (live preview cap is 59 s; 12 s overran once)
TIMEOUT = {"think": 25.0, "fast": 6.0}
SPEED_CONTROL = {"tailwind", "trickroom", "icywind", "electroweb", "bleakwindstorm", "scaryface", "thunderwave"}

INSTRUCTION = (
    "You choose which 4 Pokemon to bring and which 2 lead in a VGC doubles game (level 50, no Terastallization). "
    "Every candidate was already simulated; rollout_score_vs_default is its average simulated advantage over "
    "candidate 0 (differences below about 0.05 are noise). Pick the candidate with the best game plan against the "
    "opponent's likely leads (opponent_forecast): consider Intimidate against our physical attackers, Fake Out "
    "pressure, who controls speed (Tailwind, Trick Room, Icy Wind), spread moves, type matchups, and whether the two "
    "Pokemon in the back can handle what the leads cannot. Prefer candidate 0 unless another candidate has a concrete "
    'advantage. Return JSON only: {"id":"0","plan":"one or two sentences"}.'
)


def _summary(mon):
    return {key: mon.get(key) for key in ("species", "types", "ability", "item", "moves") if mon.get(key)}


def board_facts(board):
    """Short, verifiable facts about both rosters that matter at team preview."""
    def users(team, moves=None, ability=None):
        return [m["species"] for m in team
                if (moves and set(m.get("moves") or ()) & moves) or (ability and m.get("ability") == ability)]

    ours, theirs = board.get("team") or [], board.get("opponent_team") or []
    return {
        "opponent_intimidate": users(theirs, ability="intimidate"),
        "opponent_fake_out": users(theirs, moves={"fakeout"}),
        "opponent_speed_control": users(theirs, moves=SPEED_CONTROL),
        "our_intimidate": users(ours, ability="intimidate"),
        "our_fake_out": users(ours, moves={"fakeout"}),
        "our_speed_control": users(ours, moves=SPEED_CONTROL),
    }


def parse_id(text):
    """Extract the "id" from a JSON reply that may be wrapped in prose or code fences."""
    if not isinstance(text, str):
        return None
    for blob in re.findall(r"\{.*?\}", text, flags=re.S):
        try:
            value = json.loads(blob).get("id")
        except (ValueError, AttributeError):
            continue
        if value is not None:
            return str(value)
    return None


def shortlist(checked, chosen):
    """Simulator pick first, then the best other rows within MARGIN, with relative scores."""
    scores = {row["index"]: row["score"] for row in checked.get("rows") or () if "index" in row and "score" in row}
    if chosen not in scores:
        return []
    base = scores[chosen]
    others = sorted((i for i in scores if i != chosen and scores[i] >= base - MARGIN), key=lambda i: -scores[i])
    return [(i, round(scores[i] - base, 3)) for i in [chosen, *others][:MAX_CANDIDATES]]


class PreviewAdvisor:
    """Wraps the preview reviewer: run it unchanged, then let DeepSeek choose among near-best lineups."""

    def __init__(self, inner, service, preview, mode):
        self.inner, self.service, self.preview, self.mode = inner, service, preview, mode

    @property
    def counts(self):
        return self.inner.counts

    def __call__(self, decision, options, replies, checked, deadline):
        chosen = self.inner(decision, options, replies, checked, deadline)
        try:
            return self._advise(decision, options, checked, chosen, deadline)
        except Exception:  # never let the advisor break a preview decision
            self.inner.counts["llm_preview_error"] += 1
            return chosen

    def _advise(self, decision, options, checked, chosen, deadline):
        listed = shortlist(checked, chosen)
        timeout = min(TIMEOUT[self.mode], deadline + EXTRA_SECONDS - perf_counter())
        if len(listed) < 2 or timeout < 3. or not self.service.available:
            self.inner.counts["llm_preview_skipped"] += 1
            return chosen
        from .planning_preview import publish_sets

        board = publish_sets(decision.observation, self.inner.cards)
        forecast = [{"bring": action.get("bring"), "leads": action.get("leads"), "probability": round(weight, 2)}
                    for action, weight in list(getattr(self.preview, "opposition_forecast", ()))[:4]
                    if isinstance(action, dict)]
        candidates = {str(n): {"bring": options[i].get("bring"), "leads": options[i].get("leads"),
                               "rollout_score_vs_default": delta}
                      for n, (i, delta) in enumerate(listed)}
        state = {"our_team": [_summary(m) for m in board.get("team") or []],
                 "opponent_team": [_summary(m) for m in board.get("opponent_team") or []],
                 "facts": board_facts(board), "opponent_forecast": forecast, "candidates": candidates}
        think = self.mode == "think"
        body = {"max_tokens": 4000 if think else 300, "thinking": {"type": "enabled" if think else "disabled"},
                "messages": [{"role": "system", "content": INSTRUCTION},
                             {"role": "user", "content": json.dumps(state, ensure_ascii=True, separators=(",", ":"))}]}
        if not think:
            body |= {"temperature": .2, "response_format": {"type": "json_object"}}
        result = self.service.request(body, PREVIEW, timeout)
        picked = None
        if result is not None:
            try:
                picked = parse_id(result["choices"][0]["message"]["content"])
            except (IndexError, KeyError, TypeError):
                picked = None
            if picked not in candidates:
                self.service.records[-1]["outcome"] = "invalid_reply"
                picked = None
        final = listed[int(picked)][0] if picked is not None else chosen
        if result is not None:
            self.service.records[-1].update(accepted=picked is not None, changed=final != chosen)
        self.inner.counts["llm_preview_reviewed"] += picked is not None
        self.inner.counts["llm_preview_changed"] += final != chosen
        return final
