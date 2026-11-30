"""LLM review of draft picks: DeepSeek chooses among picks the learned draft scores as near-tied.

Enabled with POKEMON_DRAFT_LLM=fast (no thinking, ~1-2 s) or =think (thinking, slower).
Unset or "off", the shipped draft behaviour is unchanged.

Flow for each of our picks:
  1. the learned draft (DraftBundles + neural review) chooses its pick as before;
  2. that pick and up to three alternatives are scored with the same neural team-value model
     (rest of the draft projected, several noise scenarios);
  3. only candidates within MARGIN of the learned pick are shown to DeepSeek, together with
     team-building facts computed in code (types, roles, matchups, shared weaknesses);
  4. any error, timeout or invalid reply keeps the learned pick.
"""

import json
from random import Random
from statistics import fmean
from time import perf_counter

from . import guards
from .game import DRAFT, ident

ENV = "POKEMON_DRAFT_LLM"
MODES = {"fast", "think"}
MARGIN = 0.03              # value gap (win-probability units) allowed below the learned pick
EARLY_MARGIN = 0.015       # stricter for our first two picks, where raw power matters most
EARLY_PICKS = 2
MAX_CANDIDATES = 4
SCORE_SECONDS = 4.0        # time allowed for scoring candidates
RESERVE = 4.0              # seconds kept free before the pick deadline
TIMEOUT = {"fast": 6.0, "think": 8.0}

# Types for every species in the course card pool (from Showdown team-preview observations).
SPECIES_TYPES = {
    "amoonguss": ["grass", "poison"], "archaludon": ["steel", "dragon"], "arcanine": ["fire"],
    "basculegion": ["water", "ghost"], "baxcalibur": ["dragon", "ice"], "chienpao": ["dark", "ice"],
    "chiyu": ["dark", "fire"], "cresselia": ["psychic"], "dondozo": ["water"], "dragonite": ["dragon", "flying"],
    "farigiraf": ["normal", "psychic"], "fluttermane": ["ghost", "fairy"], "garchomp": ["dragon", "ground"],
    "gholdengo": ["steel", "ghost"], "greattusk": ["ground", "fighting"], "gyarados": ["water", "flying"],
    "hatterene": ["psychic", "fairy"], "incineroar": ["fire", "dark"], "indeedeef": ["psychic", "normal"],
    "ironbundle": ["ice", "water"], "ironhands": ["fighting", "electric"], "irontreads": ["ground", "steel"],
    "ironvaliant": ["fairy", "fighting"], "kingambit": ["dark", "steel"], "klefki": ["steel", "fairy"],
    "landorustherian": ["ground", "flying"], "lucario": ["fighting", "steel"], "milotic": ["water"],
    "pelipper": ["water", "flying"], "porygon2": ["normal"], "rillaboom": ["grass"], "sableye": ["dark", "ghost"],
    "salamence": ["dragon", "flying"], "sneasler": ["fighting", "poison"], "sylveon": ["fairy"],
    "talonflame": ["fire", "flying"], "thundurus": ["electric", "flying"], "tinglu": ["dark", "ground"],
    "torkoal": ["fire"], "tornadus": ["flying"], "toxapex": ["poison", "water"], "tyranitar": ["rock", "dark"],
    "urshifurapidstrike": ["fighting", "water"], "ursaluna": ["ground", "normal"], "whimsicott": ["grass", "fairy"],
    "wochien": ["dark", "grass"], "cottonee": ["grass", "fairy"], "urshifu": ["fighting", "dark"],
    "volcarona": ["bug", "fire"], "mimikyu": ["ghost", "fairy"], "grimmsnarl": ["dark", "fairy"],
    "rotomwash": ["electric", "water"], "screamtail": ["fairy", "psychic"], "rotomheat": ["electric", "fire"], "kommoo": ["dragon", "fighting"],
}
ROLE_MOVES = {
    "fakeout": "Fake Out", "tailwind": "Tailwind", "trickroom": "Trick Room", "icywind": "speed control",
    "electroweb": "speed control", "thunderwave": "speed control", "bleakwindstorm": "speed control",
    "followme": "redirection", "ragepowder": "redirection", "spore": "sleep", "yawn": "sleep pressure",
    "willowisp": "burn", "partingshot": "pivot", "uturn": "pivot", "voltswitch": "pivot", "helpinghand": "Helping Hand",
    "reflect": "screens", "lightscreen": "screens", "taunt": "Taunt", "encore": "Encore", "snarl": "special drop",
}
ROLE_ABILITIES = {
    "intimidate": "Intimidate", "prankster": "Prankster", "psychicsurge": "Psychic Terrain",
    "grassysurge": "Grassy Terrain", "drizzle": "rain", "drought": "sun", "unaware": "Unaware",
    "magicbounce": "Magic Bounce", "regenerator": "Regenerator",
}
SPEED_ROLES = {"Tailwind", "Trick Room", "speed control"}

INSTRUCTION = (
    "You are drafting a 6-card team for a VGC doubles game (level 50, no Terastallization; each player later brings "
    "4 and leads 2). Players alternate picks from a shared pool and items cannot repeat. Every candidate was scored "
    "by a team-value model; value_vs_model_pick is its estimated win-probability difference to candidate 0 "
    "(differences below about 0.03 are noise). Use the facts: prefer a pick that covers the opponent's picks "
    "(strong_into), is not threatened by many of them, does not stack a weakness the team already has, and fills a "
    "missing role (speed control, Fake Out, Intimidate, redirection). role_supply counts how many cards still in "
    "the pool offer each role: a role offered by several cards can be filled later, so with our first two picks "
    "prefer the strongest standalone threat (or deny one) over a support role. Also consider denying the opponent a "
    "card that would be strong against our team. Prefer candidate 0 unless another candidate has a concrete advantage. "
    'Return JSON only: {"id":"0","reason":"one sentence"}.'
)


def _types(card):
    return SPECIES_TYPES.get(ident(card.get("species", "")), [])


def _attack_types(card):
    """Types of the card's damaging moves we know; falls back to its own types (STAB)."""
    kinds = {guards.MOVE_TYPE[m] for m in map(ident, card.get("moves") or ()) if guards.MOVE_TYPE.get(m)
             and m not in ("fakeout",)}
    return kinds or set(_types(card))


def roles(card):
    found = {ROLE_MOVES[m] for m in map(ident, card.get("moves") or ()) if m in ROLE_MOVES}
    if ident(card.get("ability", "")) in ROLE_ABILITIES:
        found.add(ROLE_ABILITIES[ident(card["ability"])])
    return sorted(found)


def _multiplier(attack_type, card):
    foe = {"types": _types(card), "ability": ident(card.get("ability", ""))}
    return guards.effectiveness(_TYPE_PROBE[attack_type], {}, foe) if attack_type in _TYPE_PROBE else None


# One representative damaging move per type, so guards.effectiveness can be reused for type-vs-card checks.
_TYPE_PROBE = {}
for _move, _kind in guards.MOVE_TYPE.items():
    if _kind and _kind not in _TYPE_PROBE and _move not in ("fakeout", "freezedry", "hypervoice", "extremespeed",
                                                              "triattack"):
        _TYPE_PROBE[_kind] = _move
_TYPE_PROBE.setdefault("normal", "facade")


def card_facts(card, own, foes):
    """Code-computed facts for one candidate card against the current rosters."""
    strong = sorted({foe["species"] for foe in foes
                     if any((_multiplier(kind, foe) or 0) >= 2 for kind in _attack_types(card))})
    threatened = sorted({foe["species"] for foe in foes
                         if any((_multiplier(kind, card) or 0) >= 2 for kind in _attack_types(foe))})
    team = [*own, card]
    stacked = sorted(kind for kind in _TYPE_PROBE
                     if (_multiplier(kind, card) or 0) >= 2
                     and sum((_multiplier(kind, member) or 0) >= 2 for member in team) >= 3)
    return {"species": card.get("species"), "types": _types(card), "item": card.get("item"),
            "ability": card.get("ability"), "moves": card.get("moves"), "roles": roles(card),
            "strong_into": strong, "threatened_by": threatened, "adds_to_shared_weakness": stacked}


KEY_ROLES = (("speed control", SPEED_ROLES), ("Fake Out", {"Fake Out"}), ("Intimidate", {"Intimidate"}),
             ("redirection", {"redirection"}))


def team_facts(own, foes, available=()):
    def has(team, wanted):
        return any(set(roles(card)) & wanted for card in team)
    facts = {
        "our_picks": [{"species": c.get("species"), "types": _types(c), "roles": roles(c)} for c in own],
        "opponent_picks": [{"species": c.get("species"), "types": _types(c), "roles": roles(c)} for c in foes],
        "role_supply": {name: sum(bool(set(roles(card)) & wanted) for card in available)
                        for name, wanted in KEY_ROLES},
    }
    if len(own) >= EARLY_PICKS:  # with fewer picks every role is "missing"; that is not a reason to take one
        facts["we_lack"] = [name for name, wanted in KEY_ROLES if not has(own, wanted)]
    return facts


def parse_id(text):
    from .preview_llm import parse_id as parse
    return parse(text)


class DraftAdvisor:
    """Wraps the learned draft: same pick unless DeepSeek prefers a near-tied alternative."""

    def __init__(self, inner, service, mode):
        self.inner, self.service, self.mode = inner, service, mode
        self.cards = {}

    def __getattr__(self, name):  # value, prior, ... stay reachable for code that reads them
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    @property
    def counts(self):
        return self.inner.counts

    def __call__(self, decision):
        started = perf_counter()
        for card in decision.observation.get("cards") or ():
            self.cards[card["card_id"]] = card
        chosen = self.inner(decision)
        if decision.phase != DRAFT or len(decision.actions) < 2:
            return chosen
        try:
            return self._advise(decision, chosen, started)
        except Exception:  # never let the advisor break a draft pick
            self.counts["llm_draft_error"] += 1
            return chosen

    # -- scoring -----------------------------------------------------------------------------------
    def candidates(self, decision, chosen):
        from .tactics import tactical_actions

        ranked = [chosen]
        for action in tactical_actions(decision):
            if action not in ranked:
                ranked.append(action)
            if len(ranked) >= MAX_CANDIDATES:
                break
        return ranked

    def score(self, decision, ranked, deadline):
        """Mean projected team value per candidate with the learned draft's own model, or None on timeout."""
        from .draft_forecast import public_draft
        from .sim import fingerprint

        value = self.inner.value
        pool, own, foe, available, pick, order = public_draft(decision, value.project.index)
        rng = Random(fingerprint(["llm-draft-v1", pool, own, foe, pick]))
        noise = [[[rng.gauss(0., s) for _ in value.template] for s in (spread, spread)] for spread in (0., .24, .40)]
        projections = [[value.project._finish(available, (own, foe), value.project.index[action["card_id"]], order,
                                              pick, perturbation, scenario)
                        for scenario, perturbation in enumerate(noise)] for action in ranked]
        comparable = [i for i, column in enumerate(zip(*projections, strict=True)) if all(p is not None for p in column)]
        if not comparable:
            return None
        scores = []
        for hypotheses in projections:
            row = []
            for i in comparable:
                if perf_counter() > deadline:
                    return None
                teams = [[value.template[card] for card in roster] for roster in hypotheses[i]]
                row.append(value.compare_rosters(*teams))
            scores.append(fmean(row))
        return scores

    # -- LLM -------------------------------------------------------------------------------------------
    def _advise(self, decision, chosen, started):
        left = decision.seconds_left if decision.seconds_left is not None else 12.
        budget_end = started + max(0., left - RESERVE)
        ranked = self.candidates(decision, chosen)
        if len(ranked) < 2 or not self.service.available:
            self.counts["llm_draft_skipped"] += 1
            return chosen
        scores = self.score(decision, ranked, min(budget_end, perf_counter() + SCORE_SECONDS))
        if scores is None:
            self.counts["llm_draft_skipped"] += 1
            return chosen
        early = len(decision.observation.get("picked") or ()) < EARLY_PICKS
        margin = EARLY_MARGIN if early else MARGIN
        listed = [(action, round(value - scores[0], 3)) for action, value in zip(ranked, scores, strict=True)
                  if value >= scores[0] - margin]
        timeout = min(TIMEOUT[self.mode], budget_end - perf_counter())
        if len(listed) < 2 or timeout < 2.5:
            self.counts["llm_draft_skipped"] += 1
            return chosen
        obs = decision.observation
        own = [self.cards.get(c["card_id"], c) for c in obs.get("picked") or ()]
        foes = [self.cards.get(c["card_id"], c) for c in obs.get("opponent_picked") or ()]
        candidates = {str(n): card_facts(self.cards.get(action["card_id"], {"species": action["card_id"]}), own, foes)
                      | {"value_vs_model_pick": delta} for n, (action, delta) in enumerate(listed)}
        state = {"pick_number": obs.get("pick"), "our_picks_made": len(own),
                 "team": team_facts(own, foes, obs.get("cards") or ()), "candidates": candidates}
        think = self.mode == "think"
        body = {"max_tokens": 2500 if think else 200, "thinking": {"type": "enabled" if think else "disabled"},
                "messages": [{"role": "system", "content": INSTRUCTION},
                             {"role": "user", "content": json.dumps(state, ensure_ascii=True, separators=(",", ":"))}]}
        if not think:
            body |= {"temperature": .2, "response_format": {"type": "json_object"}}
        result = self.service.request(body, DRAFT, timeout)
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
        self.counts["llm_draft_reviewed"] += picked is not None
        self.counts["llm_draft_changed"] += final != chosen
        return final
