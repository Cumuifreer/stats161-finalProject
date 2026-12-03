"""Seat-visible match capture and redacted process events for the console."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from altruagent.errors import AltruAgentError
from altruagent.models import GameState, Message
from altruagent.worker import game_outcome

EVENT_PREFIX = "@werewolf "
SECRET_NAMES = {"ALTRUAGENT_OFFICIAL_AGENT_KEY", "ALTRUAGENT_AGENT_KEY", "ALTRUAGENT_CLAIM_TOKEN"}
SECRET_SHAPES = re.compile(
    r"(?i)\b(?:eak_live_|seatclaim_|sk-[\w-]*|apikey_)[\w-]{12,}|"
    r"\beyJ[\w-]+\.[\w-]+\.[\w-]+|(?<=Bearer )[\w.\-~+/=]{8,}"
)
ESCAPES = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ROLE = re.compile(r"^Your role:\s*(wolf|seer|villager)\b", re.I | re.M)
CHECKS = re.compile(r"^Your investigations:[ \t]*(.*)$", re.I | re.M)
CHECK_RESULT = re.compile(r"Player(\d+) is (wolf|villager)\b", re.I)
REFERENCE_NAME = re.compile(r"Reference (Easy|Medium|Strong)(?: \(Player\d+, AWS\))?")
PHASE_NAMES = {"day_vote": "Vote", "night_seer": "Investigation", "night_wolf": "Night action"}


class Redactor:
    def __init__(self, env):
        self.secrets = sorted(
            {v for k, v in env.items() if isinstance(v, str) and len(v) >= 8
             and (k in SECRET_NAMES or k.endswith(("_API_KEY", "_ACCESS_TOKEN")))},
            key=len, reverse=True,
        )

    def text(self, value):
        for token in self.secrets:
            value = value.replace(token, "[redacted]")
        value = SECRET_SHAPES.sub("[redacted]", value)
        return "".join(c for c in ESCAPES.sub("", value) if c.isprintable() or c in "\t\n")

    def clean(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.text(str(k)): self.clean(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [self.clean(v) for v in value]
        return value


class EventLog:
    def __init__(self, path: Path | None = None, **identity):
        self.path = path
        self.identity = identity
        self.redact = Redactor(os.environ)
        self._write_failed = False

    def emit(self, kind, *, publish=True, **fields):
        row = self.redact.clean({
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "kind": kind, **self.identity, **fields,
        })
        line = json.dumps(row, ensure_ascii=False)
        if self.path is not None:
            try:
                with open(self.path, "a", encoding="utf-8", opener=private_file) as out:
                    out.write(line + "\n")
            except OSError:
                if not self._write_failed:
                    self._write_failed = True
                    self.emit("error", message="Detailed log cannot be written", publish=True)
        if publish:
            print(EVENT_PREFIX + line, flush=True)


def private_file(path, flags):
    return os.open(path, flags, 0o600)


def flash_usage(body):
    """Reported usage and November 2026 off-peak/peak tariff estimates."""
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return {}
    prompt, output = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if any(type(value) is not int or value < 0 for value in (prompt, output)):
        return {}
    hit = usage.get("prompt_cache_hit_tokens")
    if hit is None:
        detail = usage.get("prompt_tokens_details")
        if isinstance(detail, dict):
            hit = detail.get("cached_tokens")
    if type(hit) is not int or not 0 <= hit <= prompt:
        hit = None
    miss = prompt - hit if hit is not None else None
    lower = ((hit or 0) * 0.003 + (miss or 0) * 0.15 + output * 0.6) / 1_000_000
    upper = ((hit or 0) * 0.006 + (miss if miss is not None else prompt) * 0.30 + output * 1.2) / 1_000_000
    if hit is None:
        lower += prompt * 0.003 / 1_000_000
    return {"input": prompt, "input_hit": hit, "input_miss": miss, "output": output,
            "usd_low": round(lower, 10), "usd_high": round(upper, 10)}


def course_points(role, outcome):
    if role not in {"villager", "seer", "wolf"} or outcome not in {"won", "lost"}:
        return None
    if role == "wolf":
        return 2 if outcome == "won" else -1
    return int(outcome == "won")


def practice_reference_tier(players, own_seat):
    """Infer the reference tier from a complete 7-seat Practice roster."""
    names = {p.get("position"): p.get("name") for p in players if isinstance(p, dict)}
    if set(names) != set(range(7)) or own_seat not in names:
        return None
    tiers = set()
    for seat, name in names.items():
        if seat != own_seat:
            match = REFERENCE_NAME.fullmatch(str(name or ""))
            if match is None:
                return None
            tiers.add(match[1])
    return next(iter(tiers)) if len(tiers) == 1 else None


class ObservedGame:
    """Observe the SDK session without changing its calls, returns, or recovery."""

    def __init__(self, game, context, events):
        self.game, self.context, self.events = game, context, events
        self.role = None
        self.public_status = None
        self.version = None
        self.day = self.phase = None
        self.legal = {}
        self.checks = {}
        self.deaths = set()
        self.vote_days = set()
        self.message_seqs = set()

    def __getattr__(self, name):
        return getattr(self.game, name)

    def _call(self, name, **kwargs):
        try:
            return getattr(self.game, name)(**kwargs)
        except AltruAgentError as error:
            self.events.emit("sdk_error", tool=name, code=getattr(error, "error_code", None),
                             status=getattr(error, "status_code", None), message=type(error).__name__)
            raise

    def _messages(self, messages):
        me = self.context.seat_position
        for msg in messages:
            if msg.index in self.message_seqs or msg.type != "chat":
                continue
            if msg.recipients and me != msg.sender and me not in msg.recipients:
                continue
            self.message_seqs.add(msg.index)
            self.events.emit("chat", seq=msg.index, sender=msg.sender, recipients=msg.recipients,
                             sent_at=msg.sent_at, message=msg.content)

    def _message_rows(self, result):
        rows = [*(result.get("messages") or []), *(result.get("new_messages") or [])]
        if isinstance(result.get("message"), dict):
            rows.append(result["message"])
        self._messages(
            Message.from_dict(row) for row in rows
            if isinstance(row, dict) and type(row.get("seq", row.get("index"))) is int
        )

    def observe(self, state):
        public = state.raw.get("game_state") or {}
        self.day = public.get("day")
        self.phase = public.get("phase")
        self.legal = {entry.action_id: entry.label for entry in state.legal_actions}
        if role := ROLE.search(state.observation):
            self.role = role[1].lower()
        if self.role == "seer" and (line := CHECKS.search(state.observation)):
            for seat, result in CHECK_RESULT.findall(line[1]):
                if self.checks.get(seat) != result:
                    self.checks[seat] = result
                    self.events.emit("check", day=self.day, target=int(seat), result=result)
        players = state.raw.get("players") or []
        eliminated = bool(state.raw.get("eliminated"))
        practice = self.events.identity.get("mode") == "practice"
        tier = practice_reference_tier(players, self.context.seat_position) if practice else None
        status = (state.status, state.phase, self.phase, self.role, self.day, eliminated, tier)
        if status != self.public_status:
            self.public_status = status
            self.events.emit("state", status=state.status, phase=state.phase, sub_phase=self.phase,
                             day=self.day, role=self.role, eliminated=eliminated,
                             discussion_seconds=state.raw.get("messaging_seconds_left"),
                             **({"reference_tier": tier} if practice else {}))
        self._messages(state.new_messages)
        if self.version != state.state_version:
            self.version = state.state_version
            self.events.emit("snapshot", publish=False, state_version=state.state_version,
                             phase=state.phase, observation=state.observation, legal=self.legal,
                             public=public,
                             players=[{"position": p.get("position"), "name": p.get("name")}
                                      for p in players if isinstance(p, dict)])
        for death in public.get("dead") or []:
            if isinstance(death, dict) and (player := death.get("player")) and player not in self.deaths:
                self.deaths.add(player)
                self.events.emit("death", day=death.get("day"), player=player, role=death.get("role"),
                                 cause=death.get("cause"))
        for row in public.get("vote_history") or []:
            if isinstance(row, dict) and (day := row.get("day")) is not None and day not in self.vote_days:
                self.vote_days.add(day)
                self.events.emit("ballot", day=day, votes=row.get("votes"), eliminated=row.get("eliminated"))
        return state

    def get_state(self):
        return self.observe(self._call("get_state"))

    def wait_for_update(self, **kwargs):
        return self.observe(self._call("wait_for_update", **kwargs))

    def get_legal_actions(self):
        reply = self._call("get_legal_actions")
        self.legal = {str(row["action_id"]): row.get("label") for row in reply.get("actions") or []}
        return reply

    def play_action(self, **kwargs):
        action_id = kwargs.get("action_id")
        metadata = {"phase": self.phase, "day": self.day, "action_id": action_id,
                    "label": self.legal.get(action_id), "version": kwargs["state_version"]}
        reply = self._call("play_action", **kwargs)
        self.events.emit("action", accepted=reply.get("accepted"), **metadata)
        if isinstance(reply.get("state"), dict):
            self.observe(GameState.from_mcp_state(reply["state"]))
        return reply

    def send_message(self, **kwargs):
        result = self._call("send_message", **kwargs)
        self.events.emit("message_receipt", type=kwargs.get("message_type"), accepted=result.get("accepted"),
                         phase=result.get("phase"))
        self._message_rows(result)
        return result

    def get_messages(self, **kwargs):
        reply = self._call("get_messages", **kwargs)
        self._message_rows(reply)
        return reply

    def get_result(self):
        return self._call("get_result")

    def finish(self, state):
        public = state.raw.get("game_state") or {}
        result = state.final_result or {}
        winner = public.get("winner")
        outcome = game_outcome(state, self.context.agent_id)
        if outcome in (None, "drew") and self.role in {"wolf", "seer", "villager"} and winner in {"wolf", "villager"}:
            outcome = "won" if winner == ("wolf" if self.role == "wolf" else "villager") else "lost"
        self.events.emit("result", outcome=outcome, role=self.role, winner=winner,
                         course_points=course_points(self.role, outcome),
                         platform_return=result.get("your_return"),
                         reason=state.termination_reason)
        # A final read fills in any seat-visible chat missed before an abrupt
        # window close. This never changes the outcome already recorded above.
        try:
            self.get_messages(since=-1)
        except AltruAgentError:
            pass
