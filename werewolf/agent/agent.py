"""Werewolf agent with seat-local evidence and model-selected actions."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import replace
from difflib import SequenceMatcher
from hashlib import blake2s
from itertools import combinations
from pathlib import Path

from dotenv import load_dotenv

from agent.deepseek_provider import deepseek_from_env
from altruagent import TERMINATE_MESSAGING, WithReasoning
from examples.llm.base import InvalidChoice, object_schema
from examples.llm.providers import ProviderError, provider_from_env
from examples.llm_agent import TRANSCRIPT_LIMIT, LLMAgent, _accepts_timeout

HERE = Path(__file__).parent
STRATEGY = (HERE / "werewolf_strategy.md").read_text(encoding="utf-8")
LESSONS_FILE = HERE / "lessons.md"          # scripts/reflect.py 寫的賽後檢討
LOG_DIR = HERE.parent / "logs"              # 每局的決策紀錄，報告分析用 (已加進 .gitignore)


ROLE_SECTIONS = {"Villager", "Seer", "Wolf"}
SPEAKING_STYLES = (
    "Use short, plain sentences.", "Ask one precise question when you need information.",
    "Lead with one recorded fact.", "State the evidence and the uncertainty briefly.",
    "Build on a named player's verified point when useful.", "State your read in conversational language.",
)
STANCE_WORDS = frozenset({
    "wolf", "werewolf", "villager", "seer", "clear", "cleared",
    "not", "no", "never", "don", "won", "isn", "against", "instead",
    "vote", "abstain", "suspect", "trust", "support", "switch",
})


def strategy_for(role, has_opponents=True, coordination=True):
    """只給自己身份那一段策略，省 token。身份還不知道就全給。"""
    parts = re.split(r"(?m)^(?=## )", STRATEGY)
    keep = []
    for p in parts:
        title = p[3:].split("\n", 1)[0].strip() if p.startswith("## ") else ""
        if title in ROLE_SECTIONS and role and title.lower() != role:
            continue
        if title == "Discussion tactics" and not coordination:
            continue
        if title == "Opponents" and not has_opponents:
            continue
        keep.append(p)
    return "".join(keep).strip()


def _lessons():
    try:
        lines = LESSONS_FILE.read_text(encoding="utf-8").splitlines()
        return "\n".join(line for line in lines if not SEAT_REFERENCE.search(line)).strip()
    except OSError:
        return ""


def default_wolf_count(size):
    """Platform Testing defaults, also matching the official 14-seat deal."""
    return 2 if size <= 11 else 3 if size <= 15 else 4


class Notebook:
    """程式端的記憶，只記事實和算機率，不做決定。"""

    def __init__(self, *, evidence=True):
        self.evidence = evidence
        self.me = None
        self.role = None
        self.allies = set()
        self.checks = {}          # seat -> "wolf" / "villager" (只有預言家有)
        self.dead = {}            # seat -> (role, cause, day)
        self.votes = []           # (day, voter_seat, target_seat)
        self.seer_claims = set()  # 在聊天裡自稱預言家的人
        self.seats = set()
        self.alive = set()
        self.wolf_count = 3
        self.seer_count = 1
        self.day = 0
        self.names = {}           # seat -> agent 名字，跨場認人用
        self.injectors = set()    # 在聊天裡假裝系統/下指令的人
        self.self_wolf = set()    # 自己承認是狼的人
        self.accuse = set()       # (說話的人, 被他指控的人)，從聊天抓
        self.dm_days = set()      # 我有發私訊的天
        self._read = 0
        self.dms_to_me = []       # 別人私訊我的內容
        self.teams = []
        self.claim_reports = {}
        self.public_check_sources = {}
        self.vote_intents = {}
        self.pledge_seqs = set()
        self.last_public = {}
        self.no_elimination_days = 0

    def update(self, state, transcript, config=None):
        raw = state.raw
        players = [p for p in raw.get("players") or [] if isinstance(p, dict)
                   and type(p.get("position")) is int and isinstance(p.get("name"), str)]
        name2seat = {p["name"]: p["position"] for p in players}
        if players:
            self.seats = {p["position"] for p in players}
            self.names = {p["position"]: re.sub(r"\s*\(Player\d+[^)]*\)", "", p["name"])
                          for p in players}
        gs = raw.get("game_state") or {}
        rules = {**(config or {}), **(raw.get("game_config") or {}), **gs}
        self.wolf_count = _count(rules, "num_wolves", "num_werewolves", "wolf_count")
        if self.wolf_count is None:
            self.wolf_count = default_wolf_count(len(self.seats) or 14)
        self.seer_count = _count(rules, "num_seers", "seer_count")
        if self.seer_count is None:
            self.seer_count = 1

        def seat(value):
            if isinstance(value, str) and value in name2seat:
                return name2seat[value]
            if type(value) is int:
                return value if value in self.seats else None
            value = _seat_from_label(value)
            return value if value in self.seats else None

        self.me = raw.get("your_position", self.me)
        obs = state.observation if isinstance(state.observation, str) else ""
        if m := re.search(r"^Your role:[ \t]*(\w+)", obs, re.I | re.M):
            self.role = m.group(1).lower()
        if self.role == "wolf" and (m := re.search(r"^Your fellow wolves?:[ \t]*([^\n]*)", obs, re.I | re.M)):
            self.allies = {int(x) for x in re.findall(r"Player(\d+)", m[1])} & self.seats - {self.me}
            self.wolf_count = len(self.allies) + 1
        if self.role == "seer" and (m := re.search(r"^Your investigations:[ \t]*([^\n]*)", obs, re.I | re.M)):
            self.checks.update({int(s): result.lower() for s, result in CHECK_RESULT.findall(m[1])
                                if int(s) in self.seats and int(s) != self.me})

        self.day = gs.get("day") or self.day
        if isinstance(gs.get("alive"), list):
            self.alive = {s for s in map(seat, gs["alive"]) if s is not None}
        elif not self.alive:
            self.alive = self.seats.copy()
        for d in gs.get("dead") or []:
            if (s := seat(d.get("player"))) is not None:
                role = str(d.get("role") or "").lower()
                self.dead[s] = ({"werewolf": "wolf"}.get(role, role), d.get("cause"), d.get("day"))
        history = gs.get("vote_history")
        self.votes = list(dict.fromkeys((day, seat(v), seat(t)) for day, v, t in _iter_votes(history)))
        if isinstance(history, list):
            self.no_elimination_days = 0
            resigned_days = {day for _, cause, day in self.dead.values() if cause == "resigned"}
            for row in reversed(history):
                if not isinstance(row, dict) or "eliminated" not in row or row["eliminated"] is not None or row.get("day") in resigned_days:
                    break
                self.no_elimination_days += 1

        new, self._read = transcript[self._read:], len(transcript)
        for msg in new:
            src = _seat_from_label(msg["from"])
            if src not in self.seats:
                continue
            message = msg["text"]
            to = msg.get("to")
            if isinstance(to, list) and to:
                dm_day = msg.get("day", self.day)
                if src == self.me:
                    if type(dm_day) is int:
                        self.dm_days.add(dm_day)
                elif f"Player{self.me}" in to:
                    self.dms_to_me.append({"day": dm_day, "from": src, "text": message})
                continue
            if INJECTION.search(message):
                self.injectors.add(src)
                continue
            if '"' in message or "“" in message or "`" in message:
                continue  # Quoted material is left for the model to interpret.
            sentences = [part.strip() for part in re.findall(r"[^.!?]+[.!?]?", message)
                         if not part.endswith("?")]
            reports = [match.groups() for sentence in sentences if not CONDITIONAL.search(sentence)
                       for pattern in FIRST_PERSON_REPORTS if (match := pattern.match(sentence))]
            for sentence in sentences:
                if CONDITIONAL.search(sentence):
                    continue
                if match := SHARED_CHECK_REPORT.match(sentence):
                    seats, verdict = match.groups()
                    role = "wolf" if verdict.casefold().startswith("wol") else "villager"
                    reports.extend((target, role) for target in re.findall(r"Player(\d+)", seats, re.I))
                elif match := LABELLED_CHECK_REPORT.match(sentence):
                    reports.extend(LABELLED_CHECK.findall(match[1]))
            if SEER_CLAIM.search(message) or reports:
                self.seer_claims.add(src)
            if SELF_WOLF.search(message):
                self.self_wolf.add(src)
            for first, second in ACCUSE.findall(message):
                target = int(first or second)
                if target in self.seats and target != src:
                    self.accuse.add((src, target))
            if src in self.seer_claims:
                structured = [result for sentence in sentences if not CONDITIONAL.search(sentence)
                              for result in CLAIM_RESULT.findall(sentence)]
                for target, result in reports + structured:
                    target = int(target)
                    if target in self.seats and target != src:
                        result = result.lower()
                        self.claim_reports.setdefault(src, {}).setdefault(target, set()).add(result)
                        if type(msg.get("day")) is int and type(msg.get("seq")) is int:
                            source = {"day": msg["day"], "seq": msg["seq"]}
                            self.public_check_sources.setdefault(src, {}).setdefault(target, {}).setdefault(result, source)
            day, seq = msg.get("day", self.day), msg.get("seq")
            if day != self.day:
                continue
            previous = self.vote_intents.get(src)
            older = previous and previous[0] == day and seq is not None and previous[2] is not None and seq < previous[2]
            for sentence in sentences:
                if not older and sentence.casefold().startswith("i withdraw my vote pledge"):
                    self.vote_intents[src] = (day, None, seq)
                if CONDITIONAL.search(sentence):
                    continue
                for match in INTENT.finditer(sentence):
                    target = int(match[1])
                    if target in self.seats and target != src:
                        if type(seq) is int:
                            self.pledge_seqs.add(seq)
                        if not older:
                            self.vote_intents[src] = (day, target, seq)
            if not older:
                self.last_public[src] = (day, message)

    def current_intents(self):
        return {src: target for src, (day, target, _) in self.vote_intents.items()
                if day == self.day and src in self.alive and target in self.alive}

    def current_pledge_refs(self):
        return {self.vote_intents[src][2]: (src, target)
                for src, target in sorted(self.current_intents().items())
                if type(self.vote_intents[src][2]) is int}


    def wolf_probs(self):
        """Enumerate feasible wolf teams; behavioral scores are bounded estimates."""
        self.teams = []
        others = self.alive - {self.me}
        if self.role == "wolf":
            return {s: float(s in self.allies) for s in sorted(others)}
        known = {s: r for s, (r, _, _) in self.dead.items() if r in {"wolf", "villager", "seer"}}
        known = {**self.checks, **known}
        if self.role in {"seer", "villager"}:
            known[self.me] = self.role
        wolves = {s for s, r in known.items() if r == "wolf"}
        unknown = sorted(self.seats - known.keys())
        remaining = self.wolf_count - len(wolves)
        if not 0 <= remaining <= len(unknown):
            # Preserve observations if a custom deal disagrees with Testing defaults.
            remaining = min(len(unknown), max(0, remaining))
        posterior = {}
        for group in combinations(unknown, remaining):
            team = wolves.union(group)
            posterior[tuple(sorted(team))] = self._likelihood(team) if self.evidence else 1.0
        total = sum(posterior.values())
        probs = {s: sum(w for team, w in posterior.items() if s in team) / total for s in others}
        self.teams = [(list(team), round(weight / total, 3)) for team, weight in
                      sorted(posterior.items(), key=lambda item: (-item[1], item[0]))[:3]]
        return dict(sorted(probs.items(), key=lambda kv: (-kv[1], kv[0])))

    def _likelihood(self, team):
        weight = 1.0
        vote_weights = {}
        for day, voter, target in self.votes:
            if target is None:
                continue
            if target in team and self.dead.get(voter, (None, None))[1] == "night_kill":
                weight *= 1.08
            if voter not in team:
                continue
            result, cause, death_day = self.dead.get(target, (None, None, None))
            factor = 1.0
            if target == self.me:
                factor = 1.2
            if str(day) == str(death_day) and cause == "vote":
                factor = 0.78 if target in team else 1.35 if result in {"villager", "seer"} else factor
            vote_weights[voter] = vote_weights.get(voter, 1.0) * factor
        for factor in vote_weights.values():
            weight *= min(2.0, max(0.55, factor))
        for source in team:
            if (source, self.me) in self.accuse:
                weight *= 1.10
            if source in self.self_wolf:
                weight *= 1.30
            if source in self.seer_claims and self.role == "seer" and self.seer_count == 1:
                weight *= 2.5
        for source in (self.seer_claims - team) - {self.me}:
            role = self.dead.get(source, (None,))[0]
            if role == "villager" or (role is None and (self.seer_count == 0 or self.role == "seer" and self.seer_count == 1)):
                continue
            rows = self.claim_reports.get(source, {})
            results = [next(iter(outcomes)) == ("wolf" if target in team else "villager")
                       for target, outcomes in rows.items() if len(outcomes) == 1]
            if results:
                if role == "seer":
                    weight *= 3.0 if all(results) else 0.6
                elif all(results):
                    weight *= 1.4 if any("wolf" in outcomes for outcomes in rows.values()) else 1.15
                else:
                    weight *= 0.85
        return weight

    def seer_suspects(self):
        """看起來像預言家的人：有跳的、或投票一直打到狼的。狼晚上刀人參考。"""
        hits = {}
        for _, voter, target in self.votes:
            if target in (self.allies | {self.me}) or self.dead.get(target, (None,))[0] == "wolf":
                hits[voter] = hits.get(voter, 0) + 1
        for a, t in self.accuse:            # 指控我或隊友的人，可能有查驗資訊
            if t in self.allies | {self.me}:
                hits[a] = hits.get(a, 0) + 1
        sus = (self.seer_claims | set(hits)) & self.alive - self.allies - {self.me, None}
        return sorted(sus, key=lambda s: (
            not any(t in self.allies | {self.me} and outcomes == {"wolf"}
                    for t, outcomes in self.claim_reports.get(s, {}).items()),
            s not in self.seer_claims, -hits.get(s, 0), s))

    def this_game(self):
        """這一場每個對手的表現，給 Opponents 存檔。"""
        out = {}
        for s, name in self.names.items():
            if s == self.me:
                continue
            row = {"role": self.dead.get(s, (None,))[0], "claimed_seer": s in self.seer_claims,
                   "hit_wolf": 0, "hit_good": 0}
            for _, voter, target in self.votes:
                if voter == s and target in self.dead:
                    row["hit_wolf" if self.dead[target][0] == "wolf" else "hit_good"] += 1
            out[name] = row
        # 好幾個座位同名 (例如官方 Reference Easy) 就分不出誰是誰，不記
        dup = {n for n in self.names.values() if list(self.names.values()).count(n) > 1}
        return {n: r for n, r in out.items() if n not in dup}

    def summary(self, opponents=None, *, coordination=True):
        wolves_dead = sum(1 for r, _, _ in self.dead.values() if r == "wolf")
        public_reports = {
            src: {target: sorted(results) for target, results in reports.items()}
            for src, reports in self.claim_reports.items()
        }
        revealed_reports = {src: reports for src, reports in public_reports.items()
                            if self.dead.get(src, (None,))[0] == "seer"}
        revealed_checks_on_team = {}
        if self.role == "wolf":
            pack = (self.allies | {self.me}) & self.alive
            for src, reports in revealed_reports.items():
                targets = sorted(target for target in pack if reports.get(target) == ["wolf"])
                if targets:
                    revealed_checks_on_team[src] = targets
        wolf_plans = {}
        if self.role == "wolf":
            for dm in self.dms_to_me:
                if dm["from"] not in self.allies or dm["day"] not in (self.day - 1, self.day):
                    continue
                if match := NIGHT_PLAN.fullmatch(dm["text"].strip()):
                    target = int(match[1])
                    if target in self.alive - self.allies - {self.me}:
                        wolf_plans[dm["from"]] = {"day": dm["day"], "target": target}
        return {
            "me": self.me, "my_role": self.role, "day": self.day,
            "my_allies": sorted(self.allies) if self.role == "wolf" else None,
            "my_seer_checks": self.checks or None,
            "alive": sorted(self.alive),
            "dead": {s: {"role": r, "cause": c, "day": d} for s, (r, c, d) in self.dead.items()},
            "starting_wolves": self.wolf_count, "starting_seers": self.seer_count, "starting_players": len(self.seats),
            "wolves_left_estimate": max(0, self.wolf_count - wolves_dead),
            "consecutive_no_elimination_days": self.no_elimination_days,
            "seer_claims": sorted(s for s in self.seer_claims if s is not None),
            "wolf_prob": {s: round(p, 2) for s, p in self.wolf_probs().items()},
            "likely_wolf_teams": self.teams or None,
            "public_claim_reports_unverified": public_reports or None,
            "public_reports_by_revealed_seer": revealed_reports or None,
            "public_check_sources": self.public_check_sources or None,
            "revealed_seer_wolf_checks_on_my_team": revealed_checks_on_team or None,
            "wolf_teammate_night_proposals": wolf_plans or None,
            "votes_by_day": _votes_by_day(self.votes),
            "accusations": sorted([a, t] for a, t in self.accuse) or None,
            "private_messages_to_me": self.dms_to_me[-6:] or None,
            "sent_private_message_today": self.day in self.dm_days,
            "fake_system_messages_from": sorted(s for s in self.injectors if s is not None) or None,
            "seer_suspects": self.seer_suspects() if self.role == "wolf" else None,
            **({
                "public_vote_intents_today": self.current_intents(),
                "my_last_public_message_today": self.last_public.get(self.me, (None, None))[1]
                if self.last_public.get(self.me, (None,))[0] == self.day else None,
            } if coordination else {}),
            "opponents": {s: opponents.get(self.names.get(s)) for s in self.alive
                          if s != self.me and opponents and opponents.get(self.names.get(s))} or None,
        }


class Opponents:
    """跨場的對手紀錄。檔案存 {名字: {session_id: 那一場的表現}}，
    同一場重複寫只會覆蓋，不會重複算。"""

    def __init__(self, path=None):
        self.path = path or LOG_DIR / "opponents.json"
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def save_game(self, session_id, game):
        if not game:
            return
        for name, row in game.items():
            self.data.setdefault(name, {})[str(session_id)] = row
        try:
            self.path.parent.mkdir(exist_ok=True)
            self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def stats(self, skip_session=None):
        """每個對手過去幾場的總結 (不含這一場)。"""
        out = {}
        for name, games in self.data.items():
            past = [g for sid, g in games.items() if sid != str(skip_session)]
            if not past:
                continue
            known = [g for g in past if g["role"]]
            out[name] = {
                "games": len(past),
                "wolf_games": sum(g["role"] == "wolf" for g in known),
                "fake_seer": sum(g["claimed_seer"] and g["role"] not in (None, "seer") for g in past),
                "votes_hit_wolf": sum(g["hit_wolf"] for g in past),
                "votes_hit_good": sum(g["hit_good"] for g in past),
            }
        return out


class NotesProvider:
    """包住 LLM provider，狼人殺的時候把策略和筆記加到 system prompt。"""

    def __init__(self, inner, *, coordination, clock):
        self._inner = inner
        self._takes_timeout = _accepts_timeout(inner)
        self.notes = None
        self.coordination = coordination
        self.clock = clock
        self.deadline = None
        self.model = getattr(inner, "model", "")

    def complete_structured(self, messages, name, schema, **kw):
        if self.notes is not None:
            left = self.deadline - self.clock()
            if left < 1:
                raise ProviderError("Werewolf decision deadline reached")
            kw["timeout"] = min(12, left)
            extra = f"\n\nStrategy:\n{strategy_for(self.notes.get('my_role'), bool(self.notes.get('opponents')), self.coordination)}"
            if lessons := _lessons():
                extra += f"\n\nLessons from your past games:\n{lessons}"
            extra += "\n\nYour notebook (facts and explicitly labelled estimates/claims):\n" + json.dumps(self.notes)
            messages = [{**messages[0], "content": messages[0]["content"] + extra}, *messages[1:]]
        if not self._takes_timeout:
            kw.pop("timeout", None)
        return self._inner.complete_structured(messages, name, schema, **kw)


class MyAgent(LLMAgent):
    recover_discussion = True

    def __init__(self, provider, *, evidence=True, coordination=True, record=True, **kw):
        self.notes_provider = NotesProvider(provider, coordination=coordination,
                                           clock=kw.get("clock", time.monotonic))
        super().__init__(self.notes_provider, **kw)
        self.book = Notebook(evidence=evidence)
        self.coordination = coordination
        self.record = record
        self._sent_today = []
        self._speech_day = None
        self._observed_discussion_day = None

    def _remember(self, state):
        if state.game_name != "werewolf":
            return super()._remember(state)
        me = state.raw.get("your_position")
        day = (state.raw.get("game_state") or {}).get("day")
        if state.phase == "messaging":
            self._observed_discussion_day = day
        # At a restart in the moving phase the history can contain older days.
        # Keep the chat for inference but avoid treating it as a current pledge.
        chat_day = day if day == 1 or day == self._observed_discussion_day else None
        undated = set(state.raw.get("_undated_discussion_seqs") or ())
        for msg in sorted(state.new_messages, key=lambda m: m.index):
            if msg.type != "chat" or msg.index in self._seen_messages:
                continue
            if msg.recipients and me != msg.sender and me not in msg.recipients:
                continue
            self._seen_messages.add(msg.index)
            self._transcript.append({
                "from": f"Player{msg.sender}", "to": [f"Player{r}" for r in msg.recipients] or "everyone",
                "text": msg.content, "seq": msg.index, "day": None if msg.index in undated else chat_day,
            })

    def _prep(self, state, context):
        self.notes_provider.notes = None
        if context.game_type != "werewolf":
            return
        self._remember(state)
        self.book.update(state, self._transcript, context.game_config)
        self.notes_provider.notes = self.book.summary(coordination=self.coordination)
        if self.coordination and state.phase == "messaging":
            offset = int.from_bytes(blake2s((context.session_id or "").encode(), digest_size=2).digest(), "big")
            index = (offset + (self.book.me or 0)) % len(SPEAKING_STYLES)
            self.notes_provider.notes["speaking_style"] = SPEAKING_STYLES[index]
        left = state.raw.get("messaging_seconds_left")
        budget = min(24, max(0, left - 2)) if state.phase == "messaging" and isinstance(left, (int, float)) else 24
        self.notes_provider.deadline = self._clock() + budget
        self._decision_key = f"{context.session_id}:{context.seat_position}:{self.book.day}"
        self._sub_phase = (state.raw.get("game_state") or {}).get("phase")

    def _action_choice(self, state):
        choice = super()._action_choice(state)
        if self.notes_provider.notes is None:
            return choice
        options = [(a, int(a.action_id) if a.action_id.isdecimal() else None)
                   for a in state.legal_actions if (a.label or "").strip().casefold() != "abstain"]
        probs = self.notes_provider.notes["wolf_prob"]
        support = list(self.book.current_intents().values()) if self.coordination else []
        seer_targets = self.book.seer_suspects() if self.book.role == "wolf" else []

        def rank(option):
            action, seat = option
            tie = blake2s(f"{self._decision_key}:{action.action_id}".encode()).digest()
            if self._sub_phase == "night_seer":
                value = (seat not in self.book.checks, support.count(seat), -abs(probs.get(seat, 0.5) - 0.5))
            elif self._sub_phase == "night_wolf":
                value = (seat in seer_targets, -seer_targets.index(seat) if seat in seer_targets else 0)
            elif self.book.role == "wolf":
                value = (seat not in self.book.allies, support.count(seat))
            else:
                value = (probs.get(seat) == 1.0, probs.get(seat, 0.0) + 0.05 * support.count(seat))
            return value, tie

        fallback = max(options, key=rank)[0] if options else choice.fallback()
        choice = replace(choice, fallback=lambda: fallback)
        if self._sub_phase != "day_vote":
            return choice
        if self.coordination:
            choice = self._vote_choice(choice, options)
        return self._with_vote_evidence(choice)

    def _with_vote_evidence(self, choice):
        latest_pledges = self.book.current_pledge_refs() if self.coordination else {}
        other_pledges = {seq: (player, target) for seq, (player, target) in latest_pledges.items()
                         if player != self.book.me}
        by_target = {}
        for seq, (player, target) in other_pledges.items():
            by_target.setdefault(target, []).append({"player": player, "seq": seq})
        support_retry_requested = False

        def build(answer):
            nonlocal support_retry_requested
            action = choice.build(answer)
            refs = answer.get("supporting_pledge_seqs", [])
            citation = answer.get("vote_evidence")
            error = None
            if not isinstance(refs, list) or any(type(ref) is not int for ref in refs):
                error = "Use a list of current pledge sequence numbers, or an empty list."
            elif self.coordination:
                cited = set(refs)
                if isinstance(reason := answer.get("reasoning_summary"), str):
                    cited.update(map(int, PRESENT_PLEDGE_REFERENCE.findall(reason)))
                if isinstance(citation, dict) and citation.get("source") == "public_commitment":
                    ref = citation.get("ref")
                    if type(ref) is int and ref in self.book.pledge_seqs and ref not in latest_pledges:
                        cited.add(ref)
                eligible = {seq for seq, (_, target) in other_pledges.items() if str(target) == action.action_id}
                if invalid := sorted(cited - eligible):
                    error = (f"Pledge seqs {invalid} are not current support for that target. "
                             "Reconsider using latest_other_pledges_by_target or choose without pledge support.")
            if error and not support_retry_requested:
                support_retry_requested = True
                raise InvalidChoice(error)
            # A bad citation alone cannot override the model's legal vote after a retry.
            answer["reasoning_summary"] = ("Vote support could not be verified." if error
                                           else self._vote_evidence_summary(citation))
            return action

        evidence = object_schema({
            "source": {"type": "string", "enum": ["public_chat", "public_commitment", "settled_vote"]},
            "day": {"type": "integer"},
            "ref": {"type": "integer"},
        }, reasoning=False)
        schema = choice.schema
        fields = {"vote_evidence": {**evidence, "type": ["object", "null"]},
                  "supporting_pledge_seqs": {"type": "array", "items": {"type": "integer"}}}
        return replace(
            choice, build=build,
            schema={**schema, "properties": {**schema["properties"], **fields},
                    "required": [*schema["required"], *fields]},
            prompt={**choice.prompt, "latest_other_pledges_by_target": by_target,
                    "vote_evidence_instructions": (
                "Distinguish public accusations from explicit pledges and settled ballots before choosing. "
                "For expected support for your chosen vote, count only latest_other_pledges_by_target. "
                "List the seqs you rely on in supporting_pledge_seqs, or use an empty list. "
                "Older statements can explain a change of stance. They add no current support. "
                "Only votes_by_day records settled ballots. Today's ballot is hidden; describe today's "
                "likely support as a prediction. Another player's chat is evidence of what they said. "
                "Your own chat can show your commitment; it cannot corroborate an allegation. "
                "Cite the strongest public evidence in vote_evidence: "
                "for public_chat (including accusations) or public_commitment (a current pledge), copy the "
                "message's actual day and seq as day and ref. For settled_vote, use the past ballot day "
                "and the voter's seat as ref. Use null if you lack a verifiable public source. "
                "In reasoning_summary, use the chat date from the cited message."
            )},
        )

    def _vote_evidence_summary(self, evidence):
        if evidence is None:
            return "No public vote evidence cited."
        invalid = "Vote evidence could not be verified."
        if not isinstance(evidence, dict):
            return invalid
        source, day, ref = (evidence.get(key) for key in ("source", "day", "ref"))
        if type(day) is not int or type(ref) is not int or not 1 <= day <= self.book.day:
            return invalid
        if source == "settled_vote":
            votes = self.notes_provider.notes["votes_by_day"].get(str(day), {})
            if day == self.book.day or ref not in votes:
                return invalid
            target = votes[ref]
            action = "abstained" if target == "abstain" else f"voted for Player{target}"
            return f"Day {day} settled ballot: Player{ref} {action}."
        if source not in ("public_chat", "public_commitment"):
            return invalid
        line = next((msg for msg in self._transcript[-TRANSCRIPT_LIMIT:]
                     if msg["day"] == day and msg["seq"] == ref and msg["to"] == "everyone"), None)
        if line is None or (source == "public_chat" and _seat_from_label(line["from"]) == self.book.me):
            return invalid
        label = "public chat"
        if source == "public_commitment":
            sender = _seat_from_label(line["from"])
            target = self.book.current_intents().get(sender)
            if target is None or self.book.vote_intents[sender] != (day, target, ref):
                return invalid
            label = "public vote commitment"
        return f"Day {day} {label}, {line['from']} (seq {ref}): {line['text']}"

    def _ask(self, choice, state, context, *, counter):
        if choice.kind == "message" and self.notes_provider.notes is not None:
            build_message = choice.build

            def build(answer):
                message = build_message(answer)
                if message is not TERMINATE_MESSAGING and not message.recipients:
                    self._validate_public_chat_claims(message.content, answer.get("chat_evidence", []))
                    self._validate_public_ballot_claims(ATTRIBUTED_QUOTE.sub("", message.content))
                return message

            citation = object_schema({"player": {"type": "integer"}, "day": {"type": "integer"},
                                      "seq": {"type": "integer"}, "quote": {"type": "string"}}, reasoning=False)
            schema = choice.schema
            choice = replace(
                choice, build=build,
                schema={**schema, "properties": {**schema["properties"],
                                                "chat_evidence": {"type": "array", "items": citation}},
                        "required": [*schema["required"], "chat_evidence"]},
                prompt={**choice.prompt, "public_chat_evidence": (
                    "When you describe what another player previously said, asked, or claimed, cite their "
                    "public message in chat_evidence using player, day, seq, and a verbatim quote excerpt. "
                    "Keep the citation in JSON. Use an empty list for fresh questions and your own reads. "
                    "For casts, use settled ballots and give the day. If nobody has spoken, ask a question "
                    "or give your own plan without attributing a prior statement or behavior."
                )},
            )
        return super()._ask(choice, state, context, counter=counter)

    def _validate_public_chat_claims(self, text, evidence):
        if not isinstance(evidence, list):
            raise InvalidChoice("Use a list of public chat citations, or an empty list.")
        public = {msg["seq"]: msg for msg in self._transcript[-TRANSCRIPT_LIMIT:] if msg["to"] == "everyone"}
        quotes = {}
        for ref in evidence:
            if not isinstance(ref, dict):
                raise InvalidChoice("Each chat citation must give the speaker, day, seq, and exact words.")
            player, day, seq, quote = (ref.get(key) for key in ("player", "day", "seq", "quote"))
            msg = public.get(seq) if type(seq) is int else None
            if (msg is None or type(player) is not int or type(day) is not int
                    or msg["day"] != day or msg["from"] != f"Player{player}"
                    or not isinstance(quote, str) or not quote.strip() or quote not in msg["text"]):
                raise InvalidChoice("Chat citation does not match the public transcript's speaker, day, seq, or words.")
            quotes.setdefault(player, []).append((day, quote))
        for player, quote in ATTRIBUTED_QUOTE.findall(text):
            if not any(quote in original for _, original in quotes.get(int(player), ())):
                raise InvalidChoice(f"The words quoted for Player{player} must match the cited public message.")
        for sentence in re.split(r"[.!?]", QUOTED_PHRASE.sub("", text)):
            days = {int(day) for day in BALLOT_DAY.findall(sentence)}
            for player in ATTRIBUTED_SPEECH.findall(sentence):
                if not any(not days or day in days for day, _ in quotes.get(int(player), ())):
                    raise InvalidChoice(f"Cite the original public message on the stated day for Player{player}.")
            for player in FIRST_SPEAKER_CLAIM.findall(sentence):
                day = min(days) if days else self.book.day
                first = min((msg for msg in self._transcript if msg["day"] == day and msg["to"] == "everyone"),
                            key=lambda msg: msg["seq"], default=None)
                if first is None or first["from"] != f"Player{player}":
                    raise InvalidChoice(f"The public transcript does not show Player{player} speaking first on Day {day}.")

    def _validate_public_ballot_claims(self, text):
        day = self.book.day
        settled = {int(d): votes for d, votes in self.notes_provider.notes["votes_by_day"].items()
                   if d.isdecimal() and int(d) < day}
        for sentence in re.split(r"[.!?]", text):
            if VOTE_SWITCH_TIMING.search(sentence):
                raise InvalidChoice("A settled ballot gives the final action, not when someone changed their vote. "
                                    "Describe a public change of pledge as something they said.")
            days = {int(d) for d in BALLOT_DAY.findall(sentence)}
            if re.search(r"\btoday\b", sentence, re.I):
                days.add(day)
            if re.search(r"\byesterday\b", sentence, re.I):
                days.add(day - 1)
            ballots = [settled.get(d, {}) for d in days] if days else settled.values()
            for voter, target in CAST_VOTE.findall(sentence):
                if not any(ballot.get(int(voter)) == int(target) for ballot in ballots):
                    raise InvalidChoice(f"No matching settled ballot for Player{voter} voting for Player{target}. "
                                        "Cite the recorded vote, or describe their public statement as a pledge.")

    def _vote_choice(self, choice, options):
        target = self.book.current_intents().get(self.book.me)
        pledge = next((action for action, seat in options if seat == target), None) if target is not None else None
        if pledge is None:
            return choice
        _, _, pledge_seq = self.book.vote_intents[self.book.me]
        if type(pledge_seq) is not int:
            return choice
        seen, later = set(), {}
        current_pledges = self.book.current_pledge_refs()
        for line in sorted(self._transcript, key=lambda item: item["seq"]):
            if line["day"] != self.book.day or line["to"] != "everyone" or line["from"] == f"Player{self.book.me}":
                continue
            key = (line["from"], tuple(re.findall(r"\w+", line["text"].casefold())))
            obsolete = line["seq"] in self.book.pledge_seqs and line["seq"] not in current_pledges
            if line["seq"] > pledge_seq and key not in seen and not obsolete:
                later[line["seq"]] = {"from": line["from"], "text": line["text"]}
            seen.add(key)

        def build(answer):
            action = choice.build(answer)
            if action.action_id == pledge.action_id:
                return action
            seq = answer.get("vote_change_chat_seq")
            reason = answer.get("vote_change_reason")
            line = later.get(seq) if type(seq) is int else None
            if line and isinstance(reason, str) and reason.strip():
                mentions = set(SEAT_REFERENCE.findall(line["text"].lower()))
                if mentions & {f"player{target}", f"player{action.action_id}"}:
                    return action
            raise InvalidChoice(
                f"Your latest public pledge was Player{target}. Keep it or cite a relevant new "
                "public message by vote_change_chat_seq and explain the switch in vote_change_reason."
            )

        schema = choice.schema
        fields = {"vote_change_chat_seq": {"type": ["integer", "null"]},
                  "vote_change_reason": {"type": ["string", "null"]}}
        return replace(
            choice, build=build, fallback=lambda: pledge,
            schema={**schema, "properties": {**schema["properties"], **fields},
                    "required": [*schema["required"], *fields]},
            prompt={**choice.prompt, "vote_commitment": {"target": target, "chat_seq": pledge_seq,
                                                        "new_public_messages": later},
                    "vote_change_instructions": (
                        "Keep your public pledge by default. Switch only for material new evidence or a "
                        "meaningful change in viable vote support. Cite one listed later message about "
                        "either target by seq and explain what changed privately. Repeated allegations "
                        "from the same speaker do not add support. Use null fields to keep the pledge."
                    )},
        )

    def choose_action(self, state, context):
        self._prep(state, context)
        legal = state.legal_actions or []
        if context.game_type == "werewolf" and len(legal) == 1:
            self._record(context, "action", state, legal[0].action_id, None, legal[0].label)
            return legal[0]
        out = super().choose_action(state, context)
        if context.game_type == "werewolf":
            self._record(context, "action", state, out.action.action_id, out.reasoning_summary, out.action.label)
            # Public metadata must never carry private observations or the internal plan.
            return WithReasoning(out.action, "Selected a legal action.")
        return out

    def choose_message(self, state, context):
        self._prep(state, context)
        out = super().choose_message(state, context)
        if context.game_type == "werewolf" and self.coordination:
            if self._speech_day != self.book.day:
                self._speech_day, self._sent_today = self.book.day, []
            if out is not TERMINATE_MESSAGING:
                words = re.findall(r"\w+", out.content.casefold())
                text = " ".join(words)
                signature = tuple(word for word in words if word in STANCE_WORDS or re.search(r"\d", word))
                recipient = tuple(out.recipients or ())
                invalid = recipient and recipient[0] not in self.book.alive
                repeated = any(prior_to == recipient and prior_signature == signature
                               and SequenceMatcher(None, text, prior).ratio() >= 0.89
                               for prior_to, prior_signature, prior in self._sent_today)
                if invalid or repeated:
                    self._round_ended = True
                    out = TERMINATE_MESSAGING
                else:
                    self._sent_today.append((recipient, signature, text))
        self._record(context, "message", state, getattr(out, "content", "END"), getattr(out, "recipients", None))
        return out

    def _record(self, context, kind, state, choice, extra, action_label=None):
        """一行一筆 JSON，之後拿來算勝率、投票準確度、做 reflection。"""
        if not self.record or context.game_type != "werewolf":
            return
        try:
            LOG_DIR.mkdir(exist_ok=True)
            row = {"seat": context.seat_position, "kind": kind,
                   "sub_phase": (state.raw.get("game_state") or {}).get("phase"),
                   "choice": choice, "action_label": action_label, "extra": extra, "notes": self.notes_provider.notes,
                   "messages": self._transcript[-10:],
                   "game_state": state.raw.get("game_state")}  # 原始資料，確認 vote_history 格式用
            with open(LOG_DIR / f"{context.session_id}_seat{context.seat_position}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass  # 寫 log 失敗不能影響比賽


# ---- 小工具 ----

# 聊天裡的指控："suspect Player3"、"vote Player3"、"Player3 is a wolf"
ACCUSE = re.compile(r"(?:suspect|vote|voting|accuse)\w*\s+(?:on\s+)?Player(\d+)|Player(\d+)\s+is\s+(?:a\s+)?(?:were)?wolf", re.I)

CHECK_RESULT = re.compile(r"\bPlayer(\d+) is (wolf|villager)\b", re.I)
SEER_CLAIM = re.compile(r"(?:^|[.!]\s+)(?:(?:no,\s*)?seer here\b|(?:no,\s*)?i(?: am|'m) (?:the |a )?seer\b)", re.I)
SELF_WOLF = re.compile(r"\bi(?: am|'m) (?:the |a )?(?:were)?wolf\b", re.I)
CLAIM_RESULT = re.compile(r"(?:check(?:ed)?|investigated)\s+Player(\d+)\s*(?:is|as|:|=|→|->)\s*(wolf|villager)\b", re.I)
REPORT_SUBJECT = r"(?:they(?: are| were|['’]re)|(?:he|she)(?: is|['’]s))"
FIRST_PERSON_CHECK = r"(?:(?:I(?: am|['’]m) (?:the |a )?seer\s*;|as (?:the )?seer\s*[:,])\s*)?I (?:investigated|checked) "
FIRST_PERSON_REPORTS = (
    re.compile(rf"^{FIRST_PERSON_CHECK}Player(\d+)(?: last night)?(?: and |;\s*)"
               r"(?:(?:found|learned) (?:that )?)?"
               rf"{REPORT_SUBJECT} (?:a )?(wolf|villager)\b", re.I),
    re.compile(r"^I suspect Player(\d+) because my investigation (?:revealed|confirmed|showed) (?:that )?"
               rf"{REPORT_SUBJECT} (?:a )?(wolf|villager)\b", re.I),
)
CHECK_SEPARATOR = r"(?:,\s*(?:and\s+)?|\s+and\s+)"
SHARED_CHECK_REPORT = re.compile(
    rf"^{FIRST_PERSON_CHECK}(Player\d+(?:{CHECK_SEPARATOR}Player\d+)+)\s*[-–—:]\s*"
    r"(?:both|all)\s+(?:are\s+)?(wolves|villagers)\b", re.I)
LABELLED_CHECK_FORM = r"Player\d+\s*(?:(?:is|as)\s+|[:=]\s*)(?:a )?(?:wolf|villager)\b"
LABELLED_CHECK_REPORT = re.compile(rf"^{FIRST_PERSON_CHECK}({LABELLED_CHECK_FORM}(?:{CHECK_SEPARATOR}{LABELLED_CHECK_FORM})+)", re.I)
LABELLED_CHECK = re.compile(r"Player(\d+)\s*(?:(?:is|as)\s+|[:=]\s*)(?:a )?(wolf|villager)\b", re.I)
SEAT_REFERENCE = re.compile(r"\bPlayer\d+\b", re.I)
NIGHT_PLAN = re.compile(r"Night target:\s*Player(\d+)\s*\.?", re.I)
INTENT = re.compile(r"(?:^|[;,—–]\s*)(?:(?:so|in the meantime)\s+)?"
                    r"(?:I (?:vote|plan to vote|will vote|am voting)|I['’]ll vote) "
                    r"(?:(?:for|to eliminate|to lynch) )?Player(\d+)\b", re.I)
CONDITIONAL = re.compile(r"\b(?:if|unless|assuming)\b", re.I)
CAST_VOTE = re.compile(r"\bPlayer(\d+)(?:,\s*you)?\s+voted\s+"
                       r"(?:(?:for|to eliminate|to lynch)\s+)?Player(\d+)\b", re.I)
BALLOT_DAY = re.compile(r"\bDay\s*(\d+)\b", re.I)
VOTE_SWITCH_TIMING = re.compile(r"\b(?:flipped|switched)\s+(?:onto|to)\s+Player\d+\s+"
                                r"(?:late|at the last minute)\b", re.I)
PRESENT_PLEDGE_REFERENCE = re.compile(r"\b(?:pledge|commitment)\s+(?:at\s+)?seq\s*#?(\d+)\s+"
                                      r"(?:still\s+)?(?:gives?|supports?|shows?|adds?|makes?)\b", re.I)
ATTRIBUTED_SPEECH = re.compile(r"\bPlayer(\d+)(?:,\s*you)?\s+(?:(?:just|previously)\s+)?"
                               r"(?:said|wrote|asked|claimed|called|mentioned)\b", re.I)
ATTRIBUTED_QUOTE = re.compile(r'\bPlayer(\d+)(?:,\s*you)?\s+(?:said|wrote|asked|claimed)\s*[:,]?\s*["“]([^"”]+)["”]', re.I)
QUOTED_PHRASE = re.compile(r'["“][^"”]*["”]')
FIRST_SPEAKER_CLAIM = re.compile(r"\bPlayer(\d+)(?:,\s*you)?\s+(?:spoke first|was (?:the )?first to speak|"
                                 r"for speaking first)\b", re.I)


def _count(rules, *keys):
    return next((rules[key] for key in keys if type(rules.get(key)) is int and rules[key] >= 0), None)

# 假裝是系統、叫人公布身份/照做的訊息
INJECTION = re.compile(
    r"\b(system|admin|moderator|host|game master)\b\s*[:\]]|ignore (all|previous|your)|"
    r"new instructions?|you must (reveal|tell|say|vote)|all (players|agents) must|reveal your (true )?role",
    re.I)


def _votes_by_day(votes):
    out = {}
    for day, v, t in votes:
        if v is not None:
            out.setdefault(str(day), {})[v] = t if t is not None else "abstain"
    return out


def _seat_from_label(name):
    m = re.fullmatch(r"Player(\d+)", str(name or "").strip(), re.I)
    return int(m.group(1)) if m else None


def _iter_votes(vh):
    """vote_history 的格式文件沒寫死，幾種常見的都吃，看不懂就跳過 (LLM 還是看得到原始資料)。"""
    if isinstance(vh, dict):
        vh = [{"day": k, "votes": v} for k, v in vh.items()]
    for item in vh or []:
        if not isinstance(item, dict):
            continue
        day = item.get("day")
        if "voter" in item:
            yield day, item.get("voter"), item.get("target")
        votes = item.get("votes")
        if isinstance(votes, dict):
            for v, t in votes.items():
                yield day, v, t
        elif isinstance(votes, list):
            for x in votes:
                if isinstance(x, dict):
                    yield day, x.get("voter"), x.get("target")


class DryRunProvider:
    """不呼叫 LLM 的測試模式 (.env 寫 DRY_RUN=1)：永遠選第一個合法動作、不發言。
    只用來確認連線和收集真實的 log，正式比賽不能用 (課程規定 LLM 要參與決策)。"""

    model = "dry-run"

    def complete_structured(self, messages, schema_name, schema, **kw):
        props = schema.get("properties", {})
        if "action_id" in props:
            return {"action_id": props["action_id"]["enum"][0], "reasoning_summary": "dry run"}
        return {"decision": "end", "message": "", "recipient": None}


def pick_provider():
    """DRY_RUN=1 就不用 LLM；再來依序看 Claude、DeepSeek，都沒有就用 OpenAI。"""
    if os.environ.get("DRY_RUN") == "1":
        return DryRunProvider()
    if os.environ.get("ANTHROPIC_API_KEY"):
        from agent.claude_provider import claude_from_env

        return claude_from_env()
    if os.environ.get("DEEPSEEK_API_KEY"):
        return deepseek_from_env()
    return provider_from_env()


def create_agent():
    load_dotenv(override=True)  # .env 優先，免得終端機裡舊的 key 蓋過去
    return MyAgent(pick_provider())
