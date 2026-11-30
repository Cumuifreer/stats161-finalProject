"""Offline 14-seat AltruAgent rules and independently implemented reference opponents."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field

from altruagent import TERMINATE_MESSAGING, DecisionContext, GameState, SendMessage

ROLES = ("villager", "seer", "wolf")
SEATS = 14
WORDS = 50


def deal(seed, role):
    rng = random.Random(seed)
    focal = rng.randrange(SEATS)
    roles = ["wolf"] * 3 + ["seer"] + ["villager"] * 10
    roles.remove(role)
    rng.shuffle(roles)
    roles.insert(focal, role)
    return focal, roles


def plurality(choices, *, night=False):
    counts = Counter(choice for choice in choices if choice is not None)
    if not counts:
        return None
    leaders = [seat for seat, count in counts.items() if count == max(counts.values())]
    return min(leaders) if night else leaders[0] if len(leaders) == 1 else None


@dataclass
class Table:
    roles: list[str]
    day: int = 1
    alive: set[int] = field(default_factory=lambda: set(range(SEATS)))
    dead: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    checks: dict[int, str] = field(default_factory=dict)
    messages: list[dict] = field(default_factory=list)
    stalled: int = 0
    version: int = 1
    day_chat_start: int = 0

    @staticmethod
    def name(seat):
        return f"Agent {seat} (Official)"

    def eliminate(self, seat, cause):
        if seat is not None:
            self.alive.remove(seat)
            self.dead.append({"day": self.day, "player": self.name(seat),
                              "role": self.roles[seat], "cause": cause})

    def winner(self):
        wolves = sum(self.roles[s] == "wolf" for s in self.alive)
        if not wolves:
            return "villager"
        if 2 * wolves >= len(self.alive) or self.stalled >= 3:
            return "wolf"
        return None

    def view(self, seat, sub_phase, *, discussion=False):
        role = self.roles[seat]
        target_seats = sorted(self.alive - {seat})
        prefix = {"night_seer": "Investigate", "day_vote": "Vote", "night_wolf": "Kill"}[sub_phase]
        obs = f"=== Werewolf ===\nYour role: {role.upper()}\n"
        if role == "wolf":
            allies = [f"Player{s}" for s, r in enumerate(self.roles) if r == "wolf" and s != seat]
            obs += f"Your fellow wolves: {', '.join(allies)}\n"
            if sub_phase == "night_wolf":
                target_seats = [s for s in target_seats if self.roles[s] != "wolf"]
        if role == "seer":
            reports = ", ".join(f"Player{s} is {r}" for s, r in self.checks.items())
            obs += f"Your investigations: {reports}\n" if reports else "You have not investigated anyone yet.\n"
        obs += f"Day {self.day} | phase {sub_phase} | alive {len(self.alive)}/{SEATS}\n"
        obs += "Living: " + ", ".join(f"Player{s}" for s in sorted(self.alive))
        actions = [{"action_id": str(s), "label": f"{prefix} Player{s}"} for s in target_seats]
        if sub_phase == "day_vote":
            actions.append({"action_id": str(SEATS), "label": "Abstain"})
        messages = [dict(m, recipients=list(m["recipients"])) for m in self.messages[self.day_chat_start:]
                    if not m["recipients"] or seat == m["sender"] or seat in m["recipients"]]
        raw = {
            "game_type": "werewolf", "status": "in_progress", "state_version": self.version,
            "phase": "messaging" if discussion else "moving", "your_position": seat,
            "is_current_actor": not discussion, "observation": obs, "eliminated": False,
            "game_state": {"day": self.day, "phase": sub_phase, "alive": [self.name(s) for s in sorted(self.alive)],
                           "dead": [dict(row) for row in self.dead],
                           "vote_history": [dict(row, votes=dict(row["votes"])) for row in self.history], "winner": None},
            "players": [{"position": s, "name": self.name(s), "agent_id": f"a{s}"} for s in range(SEATS)],
            "new_messages": messages if sub_phase == "day_vote" else [],
            "legal_actions": {"actions": [] if discussion else actions},
        }
        if discussion:
            raw["messaging_seconds_left"] = 120
        return GameState.from_mcp_state(raw)


CLAIM = re.compile(r"^I am the seer\b", re.I)
REPORT = re.compile(r"checked Player(\d+): (wolf|villager)", re.I)
INTENT = re.compile(r"\bI will vote Player(\d+)\b", re.I)
STYLES = {
    "balanced": ("tracker", "coalition", "skeptic", "coalition", "tracker"),
    "disciplined": ("tracker", "tracker", "skeptic", "tracker", "coalition"),
    "adversarial": ("skeptic", "bluffer", "coalition", "tracker", "bluffer"),
    "mixed": ("coalition", "skeptic", "tracker", "tracker", "bluffer"),
}


class ReferenceBot:
    """Independent policy from the player view. Seat styles differ in trust and coordination."""

    def __init__(self, seed, seat, profile):
        self.seat = seat
        self.profile = profile
        rng = random.Random(seed + 101 * seat)
        self.style = STYLES[profile][rng.randrange(len(STYLES[profile]))]
        self.ranks = {s: rng.random() for s in range(SEATS)}
        self.spoken = set()
        self.since = 0

    def read(self, state):
        gs = state.raw["game_state"]
        self.day = gs["day"]
        self.phase = gs["phase"]
        names = {p["name"]: p["position"] for p in state.raw["players"]}
        self.alive = set(map(names.__getitem__, gs["alive"]))
        self.dead = {names[d["player"]]: d["role"] for d in gs["dead"]}
        self.role = re.search(r"Your role: (\w+)", state.observation)[1].lower()
        ally_line = re.search(r"Your fellow wolves: ([^\n]*)", state.observation)
        self.pack = {self.seat}
        if self.role == "wolf":
            self.pack.update(int(x) for x in re.findall(r"Player(\d+)", ally_line[1]))
        self.checks = {int(s): r for s, r in re.findall(r"Player(\d+) is (wolf|villager)", state.observation)}
        self.claims = {}
        self.pledges = {}
        for m in state.new_messages:
            if m.recipients:
                continue
            if CLAIM.match(m.content):
                self.claims[m.sender] = {int(t): r for t, r in REPORT.findall(m.content)}
            if match := INTENT.search(m.content):
                self.pledges[m.sender] = int(match[1])
        self.support = Counter(self.pledges.values())
        self.score = Counter()
        for row in gs["vote_history"]:
            eliminated = names.get(row["eliminated"])
            for voter, target in row["votes"].items():
                v, t = names[voter], names.get(target)
                if t is None:
                    continue
                if t == eliminated:
                    self.score[v] += -0.8 if self.dead.get(t) == "wolf" else 0.35
                elif self.dead.get(eliminated) == "wolf" and self.dead.get(t) != "wolf":
                    self.score[v] += 0.45

    def vote(self):
        candidates = self.alive - self.pack
        if self.role == "wolf":
            # Coordinated wolves push a shared reachable villager. The same
            # published record lets each wolf reproduce this target.
            return max(candidates, key=lambda s: (self.support[s], self.score[s], -s))
        known_wolves = [s for s in candidates if self.checks.get(s) == "wolf"]
        if known_wolves:
            return max(known_wolves, key=lambda s: (self.support[s], self.ranks[s]))

        candidates = {s for s in candidates if self.checks.get(s) != "villager"} or candidates
        trust = 0.6 if self.style == "skeptic" else 2.5 if self.style == "tracker" else 1.5
        coordination = 0.7 if self.style in {"coalition", "bluffer"} else 0.28
        bonus = Counter()
        viable = {a: results for a, results in self.claims.items() if self.dead.get(a, "seer") == "seer"
                  and all(self.dead.get(t) is None or (self.dead[t] == "wolf") == (r == "wolf")
                          for t, r in results.items())}
        for a, results in viable.items():
            credibility = trust * (1.6 if self.dead.get(a) == "seer" else 1 / len(viable))
            bonus[a] -= 0.55 * credibility
            for t, r in results.items():
                bonus[t] += credibility if r == "wolf" else -0.6 * credibility
        return max(candidates, key=lambda s: (self.score[s] + bonus[s] + coordination * self.support[s], self.ranks[s]))

    def choose_action(self, state, context):
        self.read(state)
        legal = {int(a.action_id): a for a in state.legal_actions}
        if self.phase == "day_vote":
            target = self.vote()
        elif self.phase == "night_seer":
            target = max(legal, key=lambda s: (s not in self.checks, self.score[s], self.ranks[s]))
        else:
            # The other wolves can compute the same priority. Claims may have
            # arrived in the day before, so retain that public view.
            target = max(legal, key=lambda s: (
                any(t in self.pack and r == "wolf" for t, r in self.previous_claims.get(s, {}).items()),
                s in self.previous_claims, self.previous_pledges.get(s) in self.pack,
                -self.score[s], -s))
        return legal[target]

    def choose_message(self, state, context):
        self.read(state)
        self.previous_claims, self.previous_pledges = self.claims, self.pledges
        if self.day in self.spoken:
            return TERMINATE_MESSAGING
        self.spoken.add(self.day)
        target = self.vote()
        if self.role == "seer" and (self.style == "bluffer" or self.day >= 3 or "wolf" in self.checks.values()):
            checks = " ".join(f"Checked Player{s}: {r}." for s, r in self.checks.items())
            return SendMessage(f"I am the seer. {checks} I will vote Player{target}.")
        if self.role == "wolf" and self.seat == min(self.pack) and self.profile in {"adversarial", "mixed"} and self.day <= 2:
            covered = min(self.pack - {self.seat})
            return SendMessage(f"I am the seer. Checked Player{covered}: villager. I will vote Player{target}." if self.day == 1
                               else f"I am the seer. Checked Player{target}: wolf. I will vote Player{target}.")
        if self.style == "skeptic" and not self.claims and self.day == 1:
            return SendMessage(f"Player{target}, which concrete read would change your vote?")
        return SendMessage(f"I will vote Player{target}. " +
                           ("Can we agree on one viable option?" if self.style == "coalition"
                            else "Compare that vote with the completed public record."))


def play(seed, focal_role, profile, tested_agent, opponent_factory=ReferenceBot):
    focal, roles = deal(seed, focal_role)
    table = Table(roles)
    agents = [tested_agent if s == focal else opponent_factory(seed, s, profile) for s in range(SEATS)]
    contexts = [DecisionContext(f"offline-{profile}-{seed}-{focal_role}", None, "werewolf", f"a{s}", s)
                for s in range(SEATS)]
    order = list(range(SEATS))
    random.Random(seed ^ 399).shuffle(order)
    metrics = Counter()
    votes = []

    def act(s, phase):
        view = table.view(s, phase)
        result = agents[s].choose_action(view, contexts[s])
        action_id = str(getattr(getattr(result, "action", result), "action_id", result))
        legal = {a.action_id: a.label for a in view.legal_actions}
        assert action_id in legal, (phase, s, action_id)
        return None if legal[action_id] == "Abstain" else int(action_id)

    while table.winner() is None:
        wolves = [s for s in table.alive if roles[s] == "wolf"]
        kill = plurality([act(s, "night_wolf") for s in sorted(wolves)], night=True) if table.day > 1 else None
        if (seer := roles.index("seer")) in table.alive:
            checked = act(seer, "night_seer")
            if seer == focal:
                metrics["checks"] += 1
                metrics["unique_checks"] += checked not in table.checks
                metrics["wolf_checks"] += roles[checked] == "wolf"
            table.checks[checked] = "wolf" if roles[checked] == "wolf" else "villager"
        table.eliminate(kill, "night_kill")
        if table.winner() is not None:
            break

        # Each initial speaker gets a turn in a seeded order. Followups use
        # the same order, with terminate/quota handled per player.
        table.day_chat_start = len(table.messages)
        open_seats = table.alive.copy()
        for _ in range(5):
            for s in order:
                if s not in open_seats:
                    continue
                result = agents[s].choose_message(table.view(s, "day_vote", discussion=True), contexts[s])
                if result is TERMINATE_MESSAGING:
                    open_seats.remove(s)
                    continue
                assert isinstance(result, SendMessage) and len(result.content.split()) <= WORDS
                recipients = list(result.recipients or [])
                assert len(recipients) <= 1 and all(t != s and t in range(SEATS) for t in recipients)
                table.messages.append({"seq": len(table.messages), "sender": s, "recipients": recipients,
                                       "content": result.content, "type": "chat"})
                if s == focal:
                    metrics["messages"] += 1
                    earlier = table.messages[table.day_chat_start:-1]
                    metrics["repeat_messages"] += any(
                        m["sender"] == focal and m["content"].casefold() == result.content.casefold() for m in earlier)
            if not open_seats:
                break
        target_by_seat = {s: act(s, "day_vote") for s in sorted(table.alive)}
        executed = plurality(target_by_seat.values())
        if focal in target_by_seat:
            target = target_by_seat[focal]
            metrics["votes"] += 1
            metrics["abstains"] += target is None
            metrics["vote_hits"] += target is not None and (roles[target] == "wolf") == (focal_role != "wolf")
            metrics["vote_on_elimination"] += target is not None and target == executed
            without = plurality(t for s, t in target_by_seat.items() if s != focal)
            if executed != without:
                metrics["pivotal_votes"] += 1
                metrics["pivotal_aligned_eliminations"] += executed is not None and (
                    (roles[executed] == "wolf") == (focal_role != "wolf")
                )
            if focal_role == "seer":
                confirmed = {s for s, r in table.checks.items() if r == "wolf"} & table.alive
                if confirmed:
                    metrics["votes_with_live_checked_wolf"] += 1
                    metrics["votes_on_live_checked_wolf"] += target in confirmed
            if focal_role != "wolf" and hasattr(tested_agent, "book"):
                probabilities = tested_agent.book.wolf_probs()
                metrics["brier_sum"] += sum((p - (roles[s] == "wolf")) ** 2 for s, p in probabilities.items())
                metrics["brier_count"] += len(probabilities)
            own = [int(match[1]) for m in table.messages[table.day_chat_start:]
                   if m["sender"] == focal and not m["recipients"] and (match := INTENT.search(m["content"]))]
            if own:
                metrics["declared_ballots"] += 1
                metrics["kept_ballots"] += target == own[-1]
            votes.append(target)
        table.history.append({"day": table.day, "eliminated": table.name(executed) if executed is not None else None,
                              "votes": {table.name(s): table.name(t) if t is not None else "abstain"
                                        for s, t in target_by_seat.items()}})
        table.eliminate(executed, "vote")
        table.stalled = table.stalled + 1 if executed is None else 0
        if table.winner() is not None:
            break
        table.day += 1
        table.version += 1

    winner = table.winner()
    win = winner == ("wolf" if focal_role == "wolf" else "villager")
    points = (2 if win else -1) if focal_role == "wolf" else int(win)
    survival = next((d["day"] for d in table.dead if d["player"] == table.name(focal)), table.day)
    return {"seed": seed, "profile": profile, "role": focal_role, "seat": focal, "winner": winner, "win": win,
            "points": points, "survival_day": survival, "votes_cast": votes, **metrics}
