"""Deterministic battle guards that catch silent failures before an action is submitted.

The planner reconstructs worlds from public evidence, and that evidence does not say how
long each Pokémon has been on the field. Moves such as Fake Out therefore look valid in
search even when they are certain to fail. This module tracks own field entry turns from
the decision stream and rejects or annotates such actions. It has no heavy dependencies.
"""

import os
from random import Random
from statistics import fmean
from time import perf_counter

# Moves that only work on the user's first turn after entering the field.
FIRST_TURN_ONLY = frozenset({"fakeout", "firstimpression", "matblock"})
# Protect-like moves: consecutive use succeeds only with probability 1/3.
PROTECT_LIKE = frozenset({"protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
                          "silktrap", "burningbulwark", "obstruct", "maxguard"})
SLOTS = ("slot_0", "slot_1")

RULES_FOR_LLM = (
    "Fake Out, First Impression and Mat Block fail unless it is the user's first turn on the field "
    "(see turns_on_field: only 1 means first turn).",
    "Protect-like moves used again right after a successful Protect succeed only 1/3 of the time.",
    "A foe at very low HP can be removed by almost any hit; leaving it alive gives it free actions.",
    "Physical attackers at Attack -2 or lower deal little damage; switching out resets stat drops.",
    "Tailwind doubles our side's Speed for this turn and the next 3; Trick Room makes slower Pokemon move first "
    "for 5 turns. The rollout scores look only one turn ahead, so they undervalue these setup moves.",
)


def _move(slot_action):
    if isinstance(slot_action, dict) and slot_action.get("type") == "move":
        return slot_action.get("move_id")
    return None


def _species(mon):
    return mon.get("species") if isinstance(mon, dict) else None


class FieldTracker:
    """Remembers when each own active Pokémon entered and what it did last."""

    def __init__(self):
        self.entry = [None, None]      # (species, first decision turn) per slot
        self.last_move = [None, None]  # (species, move_id) submitted last normal turn per slot

    def update(self, decision):
        obs = decision.observation
        turn = obs.get("turn")
        active = obs.get("active") or [None, None]
        for i, slot in enumerate(SLOTS):
            # Forced replacement decisions offer only switch/pass for a slot; skip those so
            # a Pokémon entering mid-turn gets its entry stamped on its first real turn.
            if not any(_move(action.get(slot)) for action in decision.actions):
                continue
            species = _species(active[i]) if i < len(active) else None
            if species is None:
                self.entry[i] = None
            elif self.entry[i] is None or self.entry[i][0] != species:
                self.entry[i] = (species, turn)
                self.last_move[i] = None

    def turns_on_field(self, decision):
        turn = decision.observation.get("turn")
        out = []
        for entry in self.entry:
            out.append(None if entry is None or turn is None else turn - entry[1] + 1)
        return out

    def record(self, action, decision):
        active = decision.observation.get("active") or [None, None]
        for i, slot in enumerate(SLOTS):
            move = _move(action.get(slot)) if isinstance(action, dict) else None
            species = _species(active[i]) if i < len(active) else None
            self.last_move[i] = (species, move) if species and move else None


def hard_issues(action, decision, tracker):
    """Problems that make an action certainly wasteful. Non-empty means reject it."""
    issues = []
    turns = tracker.turns_on_field(decision)
    for i, slot in enumerate(SLOTS):
        move = _move(action.get(slot)) if isinstance(action, dict) else None
        if move in FIRST_TURN_ONLY and turns[i] is not None and turns[i] > 1:
            issues.append(f"{slot}: {move} fails after the first turn on the field (on field {turns[i]} turns)")
    issues.extend(immunity_issues(action, decision))
    return issues


def warnings(action, decision, tracker):
    """Risky but not certainly wrong; shown to the LLM, not enforced."""
    notes = []
    active = decision.observation.get("active") or [None, None]
    for i, slot in enumerate(SLOTS):
        move = _move(action.get(slot)) if isinstance(action, dict) else None
        last = tracker.last_move[i]
        if move in PROTECT_LIKE and last and last[0] == _species(active[i]) and last[1] in PROTECT_LIKE:
            notes.append(f"{slot}: consecutive {move} has only 1/3 success")
    return notes


def ranked_alternatives(review, selected):
    """Actions seen in the planner's depth-2 review, best first, by mean gap to each row's best."""
    gaps = {}
    actions = {}
    for menu, values in review or ():
        if not values:
            continue
        top = max(values)
        for action, value in zip(menu, values):
            key = repr(sorted((k, repr(v)) for k, v in action.items())) if isinstance(action, dict) else repr(action)
            actions[key] = action
            gaps.setdefault(key, []).append(value - top)
    order = sorted(gaps, key=lambda key: fmean(gaps[key]), reverse=True)
    return [actions[key] for key in order if actions[key] != selected]


def _slot_fallback(selected, decision, tracker):
    """Same action with each failing slot swapped for a legal non-failing choice of that slot."""
    bad_slots = {issue.split(":")[0] for issue in hard_issues(selected, decision, tracker)}
    best = None
    for legal in decision.actions:
        if hard_issues(legal, decision, tracker):
            continue
        if all(legal.get(slot) == selected.get(slot) for slot in SLOTS if slot not in bad_slots):
            replacement = [legal.get(slot) for slot in bad_slots]
            # Prefer Protect-like (safe) then any attacking move, keep the first match otherwise.
            score = sum(2 if _move(r) in PROTECT_LIKE else 1 if _move(r) else 0 for r in replacement)
            if best is None or score > best[0]:
                best = (score, legal)
    return best[1] if best else None


# ---------------------------------------------------------------------------
# v2: situational options offered to the LLM even when search ranks them lower
# ---------------------------------------------------------------------------
LOW_HP = 0.15            # a foe at or below this HP fraction is a finish target
ATTACK_DROP = -2         # physical attackers at or below this stage should consider resetting
SITUATIONAL_MEAN = -0.15  # largest average rollout sacrifice allowed for a situational option
SITUATIONAL_WORST = -0.35
SPREAD = frozenset({"alladjacentfoes", "alladjacent"})


def _key(action):
    return repr(sorted((k, repr(v)) for k, v in action.items())) if isinstance(action, dict) else repr(action)


def relative_stats(review, selected):
    """Mean and worst rollout value of each reviewed action relative to the selected action."""
    seen, actions = {}, {}
    for menu, values in review or ():
        if selected not in menu:
            continue
        base = values[menu.index(selected)]
        for action, value in zip(menu, values):
            key = _key(action)
            actions[key] = action
            seen.setdefault(key, []).append(value - base)
    return {key: (actions[key], fmean(v), min(v)) for key, v in seen.items()}


def _move_info(decision, slot_index, move_id):
    info = decision.move_info[slot_index] if slot_index < len(decision.move_info or ()) else {}
    return (info or {}).get(move_id) or {}


def low_foes(decision):
    """Opponent positions (1 or 2) with HP at or below LOW_HP, mapped to species and HP."""
    out = {}
    for j, foe in enumerate(decision.observation.get("opponents") or []):
        if isinstance(foe, dict) and not foe.get("fainted") and 0 < foe.get("hp", 0) <= LOW_HP:
            out[j + 1] = (foe.get("species"), foe.get("hp"))
    return out


def finishes(action, decision):
    """Low-HP foe positions this action attacks (single target or spread)."""
    targets = low_foes(decision)
    hit = set()
    for i, slot in enumerate(SLOTS):
        part = action.get(slot) if isinstance(action, dict) else None
        move = _move(part)
        if not move:
            continue
        info = _move_info(decision, i, move)
        if (info.get("base_power") or 0) <= 0:
            continue
        if info.get("target") in SPREAD:
            hit.update(targets)
        elif part.get("target") in targets:
            hit.add(part["target"])
    return hit


def dropped_attackers(decision):
    """Own slots whose Pokémon is at Attack <= ATTACK_DROP and has a physical move."""
    out = []
    active = decision.observation.get("active") or []
    for i, mon in enumerate(active[:2]):
        if not isinstance(mon, dict) or (mon.get("boosts") or {}).get("atk", 0) > ATTACK_DROP:
            continue
        infos = decision.move_info[i] if i < len(decision.move_info or ()) else {}
        if any((v or {}).get("category") == "physical" for v in (infos or {}).values()):
            out.append(i)
    return out


def resets(action, decision):
    """Own slots where a stat-dropped physical attacker switches out in this action."""
    return [i for i in dropped_attackers(decision)
            if isinstance(action, dict) and (action.get(SLOTS[i]) or {}).get("type") == "switch"]


def situational_options(review, selected, decision, tracker):
    """Best reviewed alternatives that finish a low-HP foe or reset a dropped attacker.

    Returns a list of (action, stats, reason). Only actions within the situational
    rollout thresholds are offered, so the LLM can never be handed a clearly losing line.
    """
    stats = relative_stats(review, selected)
    wanted = []
    if low_foes(decision) and not finishes(selected, decision):
        wanted.append(("finish", lambda a: bool(finishes(a, decision))))
    dropped = dropped_attackers(decision)
    if dropped and not resets(selected, decision):
        wanted.append(("reset", lambda a: bool(resets(a, decision))))
    speed = speed_move_wanted(decision) if speed_advice_enabled() else None
    if speed and not sets_speed(selected, speed):
        wanted.append(("speed", lambda a: sets_speed(a, speed)))
    out = []
    for reason, test in wanted:
        best = None
        for action, mean, worst in stats.values():
            if action == selected or action not in decision.actions or hard_issues(action, decision, tracker):
                continue
            if mean < SITUATIONAL_MEAN or worst < SITUATIONAL_WORST or not test(action):
                continue
            if best is None or mean > best[1]:
                best = (action, mean, worst)
        if best is not None:
            out.append((best[0], {"mean_relative_to_default": round(best[1], 3),
                                  "worst_relative_to_default": round(best[2], 3)}, reason))
    return out


def option_notes(action, decision):
    """Plain-language facts about an option for the LLM."""
    notes = []
    foes = low_foes(decision)
    for pos in sorted(finishes(action, decision)):
        species, hp = foes[pos]
        notes.append(f"attacks {species} at {hp:.0%} HP (likely knockout)")
    for pos, (species, hp) in foes.items():
        if pos not in finishes(action, decision):
            notes.append(f"leaves {species} at {hp:.0%} HP untouched")
    active = decision.observation.get("active") or []
    for i in dropped_attackers(decision):
        part = action.get(SLOTS[i]) if isinstance(action, dict) else None
        stage = active[i]["boosts"]["atk"]
        if part and part.get("type") == "switch":
            notes.append(f"switches out {active[i]['species']} to reset Attack {stage}")
        elif part and _move_info(decision, i, _move(part)).get("category") == "physical":
            notes.append(f"{active[i]['species']} attacks physically at Attack {stage} (heavily reduced damage)")
    reserves = decision.observation.get("reserves") or {}
    for slot in SLOTS:
        part = action.get(slot) if isinstance(action, dict) else None
        if part and part.get("type") == "switch":
            hp = (reserves.get(part.get("species")) or {}).get("hp")
            if hp is not None and 0 < hp <= LOW_HP + .10:
                notes.append(f"switches in {part['species']} at {hp:.0%} HP: it will likely be knocked out, "
                             "so only choose this as a deliberate sacrifice to bring another Pokemon in safely")
    return notes + effect_notes(action, decision) + speed_notes(action, decision)


# ---------------------------------------------------------------------------
# v3: optional longer battle search, bounded by the battle bank and per-turn cap
# ---------------------------------------------------------------------------
BUDGET_ENV = "POKEMON_MOVE_BUDGET"
BUDGET_MAX = 9.0          # the live per-decision cap is 17 s; search + LLM + overhead must fit
BANK_RESERVE = 60.0       # keep this much bank untouched for the endgame
BANK_TURNS = 10.0         # assume up to this many further searched turns when spreading the bank
TURN_TOTAL = 14.0         # search + DeepSeek review must finish within this many seconds


def search_budget(decision, default):
    """Search seconds for this decision. Without POKEMON_MOVE_BUDGET the default is unchanged."""
    raw = os.environ.get(BUDGET_ENV, "").strip()
    if not raw:
        return default
    try:
        wanted = min(max(float(raw), 1.0), BUDGET_MAX)
    except ValueError:
        return default
    bank = decision.bank_seconds_left
    if bank is None:
        return wanted
    affordable = (bank - BANK_RESERVE) / BANK_TURNS
    # Never go below the shipped default unless that default itself was larger than asked.
    return max(min(wanted, affordable), min(default, wanted))


# ---------------------------------------------------------------------------
# v14: more rollout seeds per scored option
# ---------------------------------------------------------------------------
# The planner scores each option with very few random rollouts: one seed when refining the
# shortlist and two when confirming the finalists. It usually finishes in ~1.5 s, so extra
# search time alone changes nothing. POKEMON_SEEDS="3,6" asks for 3 seeds in depth-1 refine
# calls and 6 in depth-2 confirmation calls. Unset keeps the shipped behaviour exactly.
SEEDS_ENV = "POKEMON_SEEDS"
SEEDS_MAX = 8
SEED_SHARE = 0.35     # one scoring call may use at most this share of the time left
SCREEN_LIMIT = 16     # depth-1 calls over more options (the 49-option wide screen) keep their seeds


def seed_targets():
    """(depth-1 seeds, depth-2 seeds) from POKEMON_SEEDS, or None when unset or invalid."""
    raw = os.environ.get(SEEDS_ENV, "").strip()
    if not raw:
        return None
    try:
        parts = [int(part) for part in raw.split(",")]
    except ValueError:
        return None
    if len(parts) == 1:
        parts *= 2
    if len(parts) != 2:
        return None
    return tuple(min(max(part, 1), SEEDS_MAX) for part in parts)


def more_seeds(seeds, total):
    """Keep the planner's own seeds first and append deterministic extra ones up to `total`."""
    seeds = list(seeds)
    if total <= len(seeds):
        return seeds
    rng = Random(str(seeds))
    return seeds + [[rng.randrange(65536) for _ in range(4)] for _ in range(total - len(seeds))]


class SeedScorer:
    """Wrap planner._score: add rollout seeds only when the measured cost fits the deadline."""

    def __init__(self, original, counts):
        self.original = original
        self.counts = counts
        self.per_branch = {}   # depth -> measured seconds per (action, reply, seed) branch

    def wanted(self, depth, actions, seeds):
        targets = seed_targets()
        if targets is None or (depth == 1 and actions > SCREEN_LIMIT):
            return seeds
        return max(seeds, targets[0] if depth == 1 else targets[1])

    def __call__(self, world, seat, actions, seeds, deadline, depth):
        base = len(seeds)
        replies = max(1, len(world[1]))
        total = self.wanted(depth, len(actions), base)
        if total > base:
            cost = self.per_branch.get(depth)
            if cost is None:
                total = base   # measure one ordinary call first
            else:
                fits = int(SEED_SHARE * (deadline - perf_counter()) / (cost * len(actions) * replies))
                total = max(base, min(total, fits))
        used = more_seeds(seeds, total)
        started = perf_counter()
        values = self.original(world, seat, actions, used, deadline, depth)
        elapsed = perf_counter() - started
        if values is None and total > base and perf_counter() + .15 < deadline:
            self.counts["seeds_retry"] += 1
            return self.original(world, seat, actions, list(seeds), deadline, depth)
        if values is not None:
            branch = elapsed / (len(actions) * replies * len(used))
            previous = self.per_branch.get(depth)
            self.per_branch[depth] = branch if previous is None else .5 * previous + .5 * branch
            if total > base:
                self.counts["seeds_expanded"] += 1
        return values


WORLDS_ENV = "POKEMON_WORLDS"
WORLDS_MAX = 4
WORLDS_MIN_BANK = 200.0   # only widen the search while plenty of bank remains


def search_worlds(decision, default):
    """Opponent hypotheses to search. Without POKEMON_WORLDS the default is unchanged."""
    raw = os.environ.get(WORLDS_ENV, "").strip()
    if not raw:
        return default
    try:
        wanted = min(max(int(raw), 1), WORLDS_MAX)
    except ValueError:
        return default
    bank = decision.bank_seconds_left
    if bank is not None and bank < WORLDS_MIN_BANK:
        return min(default, wanted)
    return wanted


# ---------------------------------------------------------------------------
# v5: type immunity (a single-target attack into a target it cannot affect)
# ---------------------------------------------------------------------------
MOVE_TYPE = {
    "aquajet": "water", "bleakwindstorm": "flying", "bodypress": "fighting", "bulletpunch": "steel",
    "closecombat": "fighting", "darkpulse": "dark", "dazzlinggleam": "fairy", "direclaw": "poison",
    "dracometeor": "dragon", "drainpunch": "fighting", "earthquake": "ground", "eruption": "fire",
    "extremespeed": "normal", "fakeout": "normal", "flareblitz": "fire", "flashcannon": "steel",
    "foulplay": "dark", "freezedry": "ice", "gigadrain": "grass", "glaiverush": "dragon",
    "grassyglide": "grass", "headlongrush": "ground", "heatwave": "fire", "highhorsepower": "ground",
    "hurricane": "flying", "hydropump": "water", "hypervoice": "normal", "icebeam": "ice",
    "iceshard": "ice", "iciclecrash": "ice", "iciclespear": "ice", "icywind": "ice",
    "ironhead": "steel", "knockoff": "dark", "kowtowcleave": "dark", "liquidation": "water",
    "makeitrain": "steel", "moonblast": "fairy", "mysticalfire": "fire", "overheat": "fire",
    "poisonjab": "poison", "pollenpuff": "bug", "psychic": "psychic", "rockslide": "rock",
    "sacredsword": "fighting", "scald": "water", "scaleshot": "dragon", "shadowball": "ghost",
    "sludgebomb": "poison", "snarl": "dark", "spiritbreak": "fairy", "suckerpunch": "dark",
    "surgingstrikes": "water", "thunderbolt": "electric", "triattack": "normal", "uturn": "bug",
    "waterfall": "water", "wavecrash": "water", "wildcharge": "electric", "woodhammer": "grass",
    "thunderclap": "electric", "voltswitch": "electric", "flamethrower": "fire",
    "earthpower": "ground", "stoneedge": "rock", "crunch": "dark", "playrough": "fairy", "outrage": "dragon",
    "drainingkiss": "fairy", "energyball": "grass", "airslash": "flying", "bravebird": "flying",
    "lowkick": "fighting", "facade": "normal", "weatherball": "normal",
}
TYPE_IMMUNE = {"normal": {"ghost"}, "electric": {"ground"}, "fighting": {"ghost"}, "poison": {"steel"},
               "ground": {"flying"}, "psychic": {"dark"}, "ghost": {"normal"}, "dragon": {"fairy"}}
ABILITY_IMMUNE = {"levitate": "ground", "flashfire": "fire", "waterabsorb": "water", "stormdrain": "water",
                  "dryskin": "water", "voltabsorb": "electric", "lightningrod": "electric", "motordrive": "electric",
                  "sapsipper": "grass", "eartheater": "ground", "wellbakedbody": "fire"}
NORMAL_CONVERSION = {"pixilate": "fairy", "aerilate": "flying", "refrigerate": "ice", "galvanize": "electric",
                     "normalize": "normal"}
GHOST_PIERCING = {"scrappy", "mindseye"}


def move_type(move, attacker):
    """Effective move type, or None when unknown or type-changing in ways we do not model."""
    mtype = MOVE_TYPE.get(move)
    ability = (attacker or {}).get("ability") or ""
    if mtype == "normal" and ability in NORMAL_CONVERSION:
        return NORMAL_CONVERSION[ability]
    return mtype


def immune(move, attacker, foe, fields=()):
    """True when this move certainly cannot affect the foe by type or a known ability."""
    mtype = move_type(move, attacker)
    if not mtype or not isinstance(foe, dict):
        return False
    types = {str(t).lower() for t in foe.get("types") or ()}
    if ABILITY_IMMUNE.get(foe.get("ability") or "") == mtype:
        return True
    blocked = TYPE_IMMUNE.get(mtype, set()) & types
    if mtype in ("normal", "fighting") and (attacker or {}).get("ability") in GHOST_PIERCING:
        blocked -= {"ghost"}
    if mtype == "ground" and "gravity" in {str(f).lower() for f in fields or ()}:
        blocked -= {"flying"}
    return bool(blocked)


def _partner_finishes_first(action, decision, slot_index, target):
    """The other slot uses a priority attack on a low-HP target, so ours may retarget after the KO."""
    other = SLOTS[1 - slot_index]
    part = action.get(other) if isinstance(action, dict) else None
    move = _move(part)
    if not move or part.get("target") != target:
        return False
    info = _move_info(decision, 1 - slot_index, move)
    foes = decision.observation.get("opponents") or []
    foe = foes[target - 1] if target - 1 < len(foes) else None
    return (info.get("priority") or 0) > 0 and (info.get("base_power") or 0) > 0 and \
        isinstance(foe, dict) and foe.get("hp", 1) <= 0.25


def immunity_issues(action, decision):
    issues = []
    active = decision.observation.get("active") or []
    foes = decision.observation.get("opponents") or []
    fields = decision.observation.get("fields") or ()
    for i, slot in enumerate(SLOTS):
        part = action.get(slot) if isinstance(action, dict) else None
        move = _move(part)
        if not move:
            continue
        info = _move_info(decision, i, move)
        target = part.get("target")
        if (info.get("base_power") or 0) <= 0 or info.get("target") in SPREAD or target not in (1, 2):
            continue
        foe = foes[target - 1] if target - 1 < len(foes) else None
        attacker = active[i] if i < len(active) else None
        if immune(move, attacker, foe, fields) and not _partner_finishes_first(action, decision, i, target):
            issues.append(f"{slot}: {move} cannot affect {foe.get('species')} (type/ability immunity)")
    return issues


# ---------------------------------------------------------------------------
# v7: type effectiveness spelled out for the LLM reviewer
# ---------------------------------------------------------------------------
SUPER = {"fire": "grass ice bug steel", "water": "fire ground rock", "electric": "water flying",
         "grass": "water ground rock", "ice": "grass ground flying dragon", "fighting": "normal ice rock dark steel",
         "poison": "grass fairy", "ground": "fire electric poison rock steel", "flying": "grass fighting bug",
         "psychic": "fighting poison", "bug": "grass psychic dark", "rock": "fire ice flying bug",
         "ghost": "psychic ghost", "dragon": "dragon", "dark": "psychic ghost", "steel": "ice rock fairy",
         "fairy": "fighting dragon dark"}
RESIST = {"normal": "rock steel", "fire": "fire water rock dragon", "water": "water grass dragon",
          "electric": "electric grass dragon", "grass": "fire grass poison flying bug dragon steel",
          "ice": "fire water ice steel", "fighting": "poison flying psychic bug fairy",
          "poison": "poison ground rock ghost", "ground": "grass bug", "flying": "electric rock steel",
          "psychic": "psychic steel", "bug": "fire fighting poison flying ghost steel fairy",
          "rock": "fighting ground steel", "ghost": "dark", "dragon": "steel", "dark": "fighting dark fairy",
          "steel": "fire water electric steel", "fairy": "fire poison steel"}
EFFECT_WORDS = {0.0: "no effect", 0.25: "doubly resisted (x0.25)", 0.5: "resisted (x0.5)", 1.0: "neutral (x1)",
                2.0: "super effective (x2)", 4.0: "super effective (x4)"}


def effectiveness(move, attacker, foe, fields=()):
    """Type multiplier of a move against a foe, or None when the move type is unknown."""
    mtype = move_type(move, attacker)
    if not mtype or not isinstance(foe, dict):
        return None
    if immune(move, attacker, foe, fields):
        return 0.0
    multiplier = 1.0
    for kind in {str(t).lower() for t in foe.get("types") or ()}:
        if kind in TYPE_IMMUNE.get(mtype, ()):
            continue  # immunity removed by Scrappy or Gravity: neutral for this type
        if move == "freezedry" and kind == "water":
            multiplier *= 2
        elif kind in SUPER.get(mtype, "").split():
            multiplier *= 2
        elif kind in RESIST.get(mtype, "").split():
            multiplier *= .5
    return multiplier


UTILITY_ATTACKS = frozenset({"bodypress", "foulplay", "knockoff", "uturn", "voltswitch", "flipturn", "partingshot",
                             "grassyglide", "fakeout", "snarl", "icywind", "electroweb", "ruination", "superfang"})
HITS = {"iciclespear": 3.5, "scaleshot": 3.5, "bulletseed": 3.5, "rockblast": 3.5, "surgingstrikes": 4.5,
        "tripleaxel": 4.0, "populationbomb": 6.0}
DOWNGRADE_RATIO = 1.8


def _power(move, row, attacker, foe, fields):
    value = effectiveness(move, attacker, foe, fields)
    if value is None:
        return None
    stab = 1.5 if move_type(move, attacker) in {str(t).lower() for t in (attacker or {}).get("types") or ()} else 1.0
    return (row.get("base_power") or 0) * HITS.get(move, 1.0) * stab * value * (row.get("accuracy") or 1.0)


def downgrades(action, decision):
    """Slots whose plain attack is clearly weaker (by type, STAB and power) than another attack on the same target.

    Utility and priority moves are exempt, and so are low-HP targets where any hit is enough."""
    issues = []
    active = decision.observation.get("active") or []
    foes = decision.observation.get("opponents") or []
    fields = decision.observation.get("fields") or ()
    for i, slot in enumerate(SLOTS):
        part = action.get(slot) if isinstance(action, dict) else None
        move = _move(part)
        row = _move_info(decision, i, move) if move else {}
        target = (part or {}).get("target")
        if (not move or move in UTILITY_ATTACKS or (row.get("base_power") or 0) <= 0 or row.get("target") in SPREAD
                or (row.get("priority") or 0) > 0 or target not in (1, 2)):
            continue
        foe = foes[target - 1] if target - 1 < len(foes) else None
        attacker = active[i] if i < len(active) else None
        if not isinstance(foe, dict) or foe.get("hp", 1) <= LOW_HP + .10:
            continue
        chosen = _power(move, row, attacker, foe, fields)
        if chosen is None:
            continue
        moves = decision.move_info[i] if i < len(decision.move_info or ()) else {}
        for other, alt in (moves or {}).items():
            if (other == move or other in UTILITY_ATTACKS or (alt.get("base_power") or 0) < 75
                    or (alt.get("priority") or 0) > 0 or alt.get("target") in SPREAD
                    or alt.get("category") != row.get("category")):
                continue  # compare physical with physical and special with special (sets differ in Atk/SpA)
            better = _power(other, alt, attacker, foe, fields)
            if better is not None and better >= DOWNGRADE_RATIO * max(chosen, 1.0):
                issues.append(f"{slot}: {move} -> {foe.get('species')} is much weaker than {other}")
                break
    return issues


def effect_notes(action, decision, priority_ok=True):
    """For each single-target attack: how effective it is, and whether this Pokemon has a clearly better-typed attack."""
    notes = []
    active = decision.observation.get("active") or []
    foes = decision.observation.get("opponents") or []
    fields = decision.observation.get("fields") or ()
    for i, slot in enumerate(SLOTS):
        part = action.get(slot) if isinstance(action, dict) else None
        move = _move(part)
        info = _move_info(decision, i, move) if move else {}
        target = (part or {}).get("target")
        if not move or (info.get("base_power") or 0) <= 0 or info.get("target") in SPREAD or target not in (1, 2):
            continue
        if not priority_ok and (info.get("priority") or 0) > 0:
            continue  # priority attacks (Sucker Punch, Fake Out, Aqua Jet) are chosen for speed, not damage
        foe = foes[target - 1] if target - 1 < len(foes) else None
        attacker = active[i] if i < len(active) else None
        value = effectiveness(move, attacker, foe, fields)
        if value is None:
            continue
        text = f"{move} -> {foe.get('species')}: {EFFECT_WORDS.get(value, f'x{value:g}')}"
        moves = decision.move_info[i] if i < len(decision.move_info or ()) else {}
        better = [(effectiveness(other, attacker, foe, fields) or 0, other) for other, row in (moves or {}).items()
                  if other != move and (row.get("base_power") or 0) >= 60 and row.get("target") not in SPREAD]
        best = max(better, default=(0, None))
        if best[1] and best[0] >= 2 * max(value, .25):
            text += f"; {best[1]} would be {EFFECT_WORDS.get(best[0], f'x{best[0]:g}')}"
        notes.append(text)
    return notes


# ---------------------------------------------------------------------------
# v11: speed control (Tailwind / Trick Room) as a situational option
# ---------------------------------------------------------------------------
SPEED_ENV = "POKEMON_SPEED_ADVICE"
# Base Speed for the course card pool (Showdown dex values).
BASE_SPEED = {
    "amoonguss": 30, "archaludon": 85, "arcanine": 95, "basculegion": 78, "baxcalibur": 87, "chienpao": 135,
    "chiyu": 100, "cresselia": 85, "dondozo": 35, "dragonite": 80, "farigiraf": 60, "fluttermane": 135,
    "garchomp": 102, "gholdengo": 84, "greattusk": 87, "gyarados": 81, "hatterene": 29, "incineroar": 60,
    "indeedeef": 85, "ironbundle": 136, "ironhands": 50, "irontreads": 106, "ironvaliant": 116, "kingambit": 50,
    "klefki": 75, "landorustherian": 91, "lucario": 90, "milotic": 81, "pelipper": 65, "porygon2": 60,
    "rillaboom": 85, "sableye": 50, "salamence": 100, "sneasler": 120, "sylveon": 60, "talonflame": 126,
    "thundurus": 111, "tinglu": 45, "torkoal": 20, "tornadus": 111, "toxapex": 35, "tyranitar": 61,
    "urshifurapidstrike": 97, "urshifu": 97, "ursaluna": 50, "whimsicott": 116, "wochien": 70, "screamtail": 111,
    "grimmsnarl": 60, "volcarona": 100, "mimikyu": 96, "rotomwash": 86, "rotomheat": 86, "kommoo": 85,
}
SPEED_MARGIN = 1.1   # a foe counts as faster only if its base Speed is >10% higher


SPEED_SETTER_MIN_HP = 0.4


def speed_mode():
    """'force' (set speed control directly), 'on' (offer it to the LLM) or '' (off)."""
    value = os.environ.get(SPEED_ENV, "").strip().lower()
    return "force" if value == "force" else "on" if value in ("on", "1", "true", "yes") else ""


def speed_advice_enabled():
    return bool(speed_mode())


def forced_speed(selected, decision, tracker):
    """The selected action with one slot changed to Tailwind / Trick Room when that flips who moves first.

    The partner keeps its selected action. Returns None when the rule does not apply, the setter is
    below SPEED_SETTER_MIN_HP, the setter's chosen move would finish a low-HP foe, or no legal
    action matches."""
    move = speed_move_wanted(decision)
    if not move or sets_speed(selected, move) or not isinstance(selected, dict):
        return None
    active = decision.observation.get("active") or []
    finishing = finishes(selected, decision)
    for i, slot in enumerate(SLOTS):
        info = decision.move_info[i] if i < len(decision.move_info or ()) else {}
        mon = active[i] if i < len(active) else None
        if move not in (info or {}) or not isinstance(mon, dict) or mon.get("hp", 0) < SPEED_SETTER_MIN_HP:
            continue
        own = selected.get(slot) or {}
        if finishing and _move(own) and (own.get("target") in finishing
                                         or _move_info(decision, i, _move(own)).get("target") in SPREAD):
            continue  # keep a knockout on a low-HP foe
        other = SLOTS[1 - i]
        for action in decision.actions:
            if _move(action.get(slot)) == move and action.get(other) == selected.get(other):
                if not hard_issues(action, decision, tracker):
                    return action
    return None


def _speed(mon):
    return BASE_SPEED.get((mon or {}).get("species") or "") if isinstance(mon, dict) else None


def _conditions(values):
    return {str(v).lower().replace(" ", "") for v in values or ()}


def speed_move_wanted(decision):
    """'tailwind' or 'trickroom' when setting it now would flip who moves first, else None."""
    obs = decision.observation
    ours = [(i, m) for i, m in enumerate((obs.get("active") or [])[:2]) if _speed(m)]
    foes = [m for m in obs.get("opponents") or () if _speed(m)]
    if not ours or not foes:
        return None
    moves = {i: set((decision.move_info[i] if i < len(decision.move_info or ()) else {}) or {}) for i, _ in ours}
    if (any("tailwind" in m for m in moves.values()) and "tailwind" not in _conditions(obs.get("side_conditions"))
            and "trickroom" not in _conditions(obs.get("fields"))):
        flips = any(_speed(f) > SPEED_MARGIN * _speed(m) and 2 * _speed(m) > SPEED_MARGIN * _speed(f)
                    for _, m in ours for f in foes)
        if flips:
            return "tailwind"
    if (any("trickroom" in m for m in moves.values()) and "trickroom" not in _conditions(obs.get("fields"))
            and "tailwind" not in _conditions(obs.get("side_conditions"))):  # our Tailwind would fight Trick Room
        mine = sum(_speed(m) for _, m in ours) / len(ours)
        theirs = sum(_speed(f) for f in foes) / len(foes)
        if theirs > 1.3 * mine:
            return "trickroom"
    return None


def sets_speed(action, move):
    return isinstance(action, dict) and any(_move(action.get(slot)) == move for slot in SLOTS)


def speed_notes(action, decision):
    notes = []
    obs = decision.observation
    ours = [m for m in (obs.get("active") or [])[:2] if _speed(m)]
    foes = [m for m in obs.get("opponents") or () if _speed(m)]
    if sets_speed(action, "tailwind"):
        flipped = sorted({f"{m['species']} now outspeeds {f['species']}" for m in ours for f in foes
                          if _speed(f) > SPEED_MARGIN * _speed(m) and 2 * _speed(m) > SPEED_MARGIN * _speed(f)})
        notes.append("sets Tailwind (our Speed doubles this turn and the next 3)"
                     + (": " + "; ".join(flipped) if flipped else ""))
    if sets_speed(action, "trickroom"):
        notes.append("sets Trick Room (slower Pokemon move first for 5 turns): our team is slower than theirs")
    return notes


def repair(selected, decision, tracker, review):
    """Return (action, reason). reason is None when the selected action is kept."""
    issues = hard_issues(selected, decision, tracker)
    if not issues:
        return selected, None
    for action in ranked_alternatives(review, selected):
        if action in decision.actions and not hard_issues(action, decision, tracker):
            return action, "; ".join(issues)
    fallback = _slot_fallback(selected, decision, tracker)
    if fallback is not None:
        return fallback, "; ".join(issues)
    return selected, None
