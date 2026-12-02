"""Clock-bounded live bridge for the frozen full champion."""

import atexit
import json
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
import os
import subprocess
import sys
from threading import Thread
from time import monotonic

import psutil

from .game import BATTLE, DECISION_LIMIT, DRAFT, PREVIEW
from .chatgpt_oauth import MODEL as GPT, Session
from .live import LiveAgent
from .policy import heuristic
from .release_assets import PROJECT, asset_root, verify
from .release_evidence import own_seat
from .research_ai85.providers import FLASH, JEV, KEY_NAMES


CAPS = {DRAFT: 12., PREVIEW: 59., BATTLE: 17.}
LIMITS = {JEV: 1, FLASH: 64}


def check_assets():
    assets = asset_root()
    verify(assets)
    quicksilver = assets / "fixtures/quicksilver/pokemon/sim"
    for root, name in ((PROJECT, "pokemon-showdown"), (quicksilver, "@pkmn/sim")):
        path = f"node_modules/{name}"
        lock = json.loads((root / "package-lock.json").read_text(encoding="utf-8"))
        installed = root / path / "package.json"
        if not installed.is_file() or json.loads(installed.read_text(encoding="utf-8"))["version"] != lock["packages"][path]["version"]:
            raise ValueError(f"Run npm ci in {root} for the locked {name} package")
    return assets


class BoundedWorker:
    def __init__(self, assets):
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-m", "pokemon_agent.release_runtime", str(assets)],
            cwd=PROJECT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
        )
        self.requests, self.replies = Queue(), Queue()
        self.reader = Thread(target=self._exchange, daemon=True)
        self.reader.start()

    def _exchange(self):
        try:
            while line := self.process.stdout.readline():
                self.replies.put(json.loads(line))
                if (payload := self.requests.get()) is None:
                    return
                self.process.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
                self.process.stdin.flush()
        except (ValueError, OSError):
            pass
        finally:
            self.process.stdout.close()
            self.process.stdin.close()
            self.replies.put({"error": "worker_closed"})

    def receive(self, deadline):
        try:
            response = self.replies.get(timeout=max(0., deadline - monotonic()))
        except Empty:
            raise TimeoutError("release worker exceeded the clock") from None
        if error := response.get("error"):
            raise RuntimeError(error)
        return response

    def close(self):
        self.requests.put(None)
        if self.process.poll() is None:
            try:
                children = psutil.Process(self.process.pid).children(recursive=True)
            except psutil.Error:
                children = []
            try:
                self.process.kill()
            except ProcessLookupError:
                pass
            for child in children:
                try:
                    child.kill()
                except psutil.Error:
                    pass


class FullReleaseAgent(LiveAgent):
    def __init__(self, assets=None, *, worker_type=BoundedWorker, battle_model=FLASH):
        super().__init__(heuristic)
        self.assets = assets if assets is not None else check_assets()
        self.worker_type = worker_type
        self.worker = worker_type(self.assets)
        self.ready = False
        self.restore_next = True
        self.history = {}
        self.battle_model = battle_model
        self.limits = {JEV: LIMITS[JEV], battle_model: LIMITS[FLASH]}
        self.last = {}
        atexit.register(self.close)

    def _reset_worker(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None
        self.ready = False
        self.restore_next = True

    def close(self):
        self._reset_worker()
        atexit.unregister(self.close)

    def choose_decision(self, decision, raw, templates, context):
        entered = monotonic()
        left = DECISION_LIMIT[decision.phase] if decision.seconds_left is None else decision.seconds_left
        if decision.bank_seconds_left is not None:
            left = min(left, decision.bank_seconds_left)
        available = min(CAPS[decision.phase], left - min(2., max(.3, .18 * left)))
        deadline = entered + max(0., available)
        try:
            if available <= .15:
                self.last = {"source": "clock_fallback", "action": heuristic(decision)}
            else:
                if self.worker is None:
                    self.worker = self.worker_type(self.assets)
                if not self.ready:
                    self.worker.receive(deadline)
                    self.ready = True
                snapshot = replace(decision, seconds_left=min(left, deadline - monotonic() + 2.)).snapshot()
                request = {"decision": snapshot, "raw": raw if decision.phase == BATTLE else {},
                           "templates": templates, "seat": own_seat(raw, getattr(context, "seat_position", None))}
                if self.restore_next:
                    request.update(restore=self.history.copy(), limits=self.limits.copy())
                    if self.battle_model != FLASH:
                        request["battle_model"] = self.battle_model
                self.worker.requests.put(request)
                self.last = self.worker.receive(deadline)
                decision.validate(self.last["action"])
                self.restore_next = False
        except (TimeoutError, OSError, RuntimeError, ValueError, KeyError) as error:
            interrupted = not self.restore_next or self.ready
            if interrupted and decision.phase in (PREVIEW, BATTLE):
                model = JEV if decision.phase == PREVIEW else self.battle_model
                self.limits[model] = max(0, self.limits[model] - 1)
            self._reset_worker()
            reason = "timeout" if isinstance(error, TimeoutError) else "worker_error"
            self.last = {"source": reason + "_fallback", "action": heuristic(decision)}
        for record in self.last.get("api", ()):
            model = record["model_requested"]
            self.limits[model] = max(0, self.limits[model] - 1)
            if record["outcome"] in ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 429", "oauth_unavailable"):
                self.limits[model] = 0
            if filename := os.environ.get("POKEMON_CONSOLE_USAGE_FILE"):
                try:
                    with Path(filename).open("a", encoding="utf-8") as usage:
                        usage.write(json.dumps(record) + "\n")
                except OSError:
                    pass
        if decision.phase == DRAFT and decision.observation["pick"] in (1, 2):
            self.history["draft"] = decision.snapshot()
        if decision.phase == PREVIEW:
            self.history.update(preview=decision.snapshot(), selected=self.last["action"],
                                metadata=self.last.get("metadata"))
            if self.last["source"] == "clock_fallback" and self.ready:
                # The running worker did not observe the lineup returned to the platform.
                self._reset_worker()
        self.source = self.last["source"]
        return self.last["action"]


class FullTestingAgent(FullReleaseAgent):
    def choose_action(self, state, context):
        if getattr(context, "tournament_id", None):
            raise ValueError("Full release only accepts Testing assignments")
        return super().choose_action(state, context)


def preflight(*, battle_model=FLASH):
    if battle_model == GPT:
        Session().require_connection()
    missing = [KEY_NAMES[model] for model in (JEV, battle_model)
               if model in KEY_NAMES and not os.environ.get(KEY_NAMES[model], "").strip()]
    if missing:
        raise ValueError("Configure " + ", ".join(missing))
    worker = BoundedWorker(check_assets())
    try:
        worker.receive(monotonic() + 35.)
    finally:
        worker.close()
