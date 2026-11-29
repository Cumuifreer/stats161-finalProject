"""Deterministic battle guards that catch silent failures before an action is submitted.

The planner reconstructs worlds from public evidence, and that evidence does not say how
long each Pokémon has been on the field. Moves such as Fake Out therefore look valid in
search even when they are certain to fail. This module tracks own field entry turns from
the decision stream and rejects or annotates such actions. It has no heavy dependencies.
"""

from statistics import fmean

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
