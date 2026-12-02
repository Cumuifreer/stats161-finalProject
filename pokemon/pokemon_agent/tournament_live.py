"""Formal-match wrapper for the frozen release and its seat-local recovery state."""

from hashlib import blake2s
import json
import re
from time import monotonic

from .chatgpt_oauth import MODEL as GPT
from .game import BATTLE, DRAFT, PREVIEW, Decision
from .live import match_tag
from .release_assets import PROJECT
from .release_live import LIMITS, FullReleaseAgent
from .research_ai85.providers import FLASH, JEV


DEFAULT_RESUME_DIR = PROJECT / "captures/console/tournament-recovery"
LINEUP_FIELDS = ("preview", "selected", "metadata")
RECOVERY_LIMITS = LIMITS | {GPT: LIMITS[FLASH]}


class FullTournamentAgent(FullReleaseAgent):
    def __init__(self, *args, resume_dir=DEFAULT_RESUME_DIR, **kwargs):
        super().__init__(*args, **kwargs)
        self.resume_dir = resume_dir
        self.checkpoint = None
        self.receipts = None
        self.confirmed_preview = {}
        self.saved_limits = {}
        self.pending = None

    def _restore_seat(self, context):
        seat = json.dumps([context.tournament_id, context.session_id, context.seat_position, context.agent_id])
        key = blake2s(seat.encode(), digest_size=16).hexdigest()
        checkpoint = self.resume_dir / f"{key}.json"
        if checkpoint == self.checkpoint:
            return
        if self.checkpoint is not None:
            raise ValueError("A Tournament agent instance plays one assigned seat")
        self.checkpoint = checkpoint
        if self.capture:
            self.receipts = self.capture.parent / "receipts" / self.capture.name
        try:
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            history, limits = saved["history"], saved["limits"]
            if not isinstance(history, dict) or not isinstance(limits, dict) or JEV not in limits or len(limits) < 2:
                raise ValueError("Invalid recovery checkpoint")
            if any(type(n) is not int or not 0 <= n <= RECOVERY_LIMITS[k] for k, n in limits.items()):
                raise ValueError("Invalid model request limits")
            confirmed = {}
            if "preview" in history:
                preview = Decision.from_snapshot(history["preview"])
                if preview.phase != PREVIEW:
                    raise ValueError("Invalid Preview checkpoint")
                preview.validate(history["selected"])
                confirmed = {field: history[field] for field in LINEUP_FIELDS}
            if "draft" in history and Decision.from_snapshot(history["draft"]).phase != DRAFT:
                raise ValueError("Invalid Draft checkpoint")
            self.history = history
            self.confirmed_preview = confirmed
            self.saved_limits = limits
            self.limits.update({model: limits[model] for model in self.limits.keys() & limits.keys()})
            print(f"Tournament recovery loaded for seat {key[:8]}", flush=True)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError):
            print("Tournament recovery checkpoint could not be loaded", flush=True)

    def _save_checkpoint(self):
        history = self.confirmed_preview.copy()
        if "draft" in self.history:
            history["draft"] = self.history["draft"]
        try:
            self.resume_dir.mkdir(parents=True, exist_ok=True)
            pending = self.checkpoint.with_suffix(".tmp")
            pending.write_text(json.dumps({"history": history, "limits": self.saved_limits | self.limits}), encoding="utf-8")
            pending.replace(self.checkpoint)
        except OSError:
            print("Tournament recovery checkpoint could not be saved", flush=True)

    def _discard_unconfirmed_lineup(self):
        for field in LINEUP_FIELDS:
            self.history.pop(field, None)
        self.history.update(self.confirmed_preview)
        self._reset_worker()

    def choose_action(self, state, context):
        if not context.tournament_id:
            raise ValueError("This entry only accepts Tournament assignments")
        started = monotonic()
        self._restore_seat(context)
        if self.pending is not None and self.pending["decision_phase"] == PREVIEW:
            self._discard_unconfirmed_lineup()
        previous_limits = self.limits.copy()
        old_draft = self.history.get("draft")
        action = super().choose_action(state, context)
        self.pending = {"decision_phase": state.phase, "sent_version": state.state_version, "source": self.source,
                        "turn": state.raw["observation"].get("turn"), "started": started}
        if old_draft != self.history.get("draft") or previous_limits != self.limits:
            self._save_checkpoint()
        return action

    def on_action_result(self, result, context):
        if self.pending is None:
            return
        row, self.pending = self.pending, None
        error = result.get("error") or result.get("error_code")
        accepted = not error and all(result.get(field) is not False for field in ("ok", "success", "accepted"))
        if row["decision_phase"] == PREVIEW:
            if accepted:
                self.confirmed_preview = {field: self.history[field] for field in LINEUP_FIELDS}
                self._save_checkpoint()
            else:
                self._discard_unconfirmed_lineup()
        if self.receipts:
            row.update(match=match_tag(context), seat=f"p{context.seat_position + 1}" if context.seat_position in (0, 1) else None,
                       accepted=accepted, elapsed_ms=round((monotonic() - row.pop("started")) * 1000, 2))
            if isinstance(error, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{1,48}", error):
                row["error_code"] = error
            try:
                self.receipts.parent.mkdir(parents=True, exist_ok=True)
                with self.receipts.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(row) + "\n")
            except OSError:
                self.receipts = None
                print("Tournament action receipt log is unavailable", flush=True)
