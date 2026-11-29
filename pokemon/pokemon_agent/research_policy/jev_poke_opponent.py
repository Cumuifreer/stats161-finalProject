"""Run the pinned Jev-Poke doubles policy with local Showdown and TypeSafe transport."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
from time import perf_counter
from zipfile import ZipFile

from ..draft_league import read, save
from ..game import DRAFT, PREVIEW, ident
from ..joint import JointPolicy
from ..research_ai85.providers import select_jev
from ..tactics import SLOTS


COMMIT = "9dd680aac460fe37e2907432664f1534cf994e1a"
SOURCE_SHA256 = "978f63232e6fdcea00cf614b7866e2dfc94a9d5afa1179dead19877875c1e227"
RUNTIME = Path(__file__).with_name("jev_poke_runtime.mjs")
SHOWDOWN = Path("node_modules/pokemon-showdown")
SOURCES = (
    "decide/answers", "decide/battle-goal", "decide/fallback", "decide/force-switch",
    "decide/hard-directives", "decide/policy", "decide/scene", "decide/team-preview",
    "decide/turn", "dex/index", "dex/priors", "jev/deadline", "learn/store", "ps/choose",
    "state/analysis", "state/battle-context", "state/calc", "state/opponent-notes",
    "state/protocol", "state/request", "state/serialize", "state/speed-control", "state/tracker",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def assets(runtime):
    return {p.relative_to(runtime).as_posix(): digest(p)
            for p in sorted(runtime.rglob("*")) if p.is_file() and p.name != "manifest.json"}


def install(source, runtime):
    if digest(source) != SOURCE_SHA256:
        raise ValueError("The Jev-Poke source differs from the reviewed commit")
    runtime.mkdir(parents=True, exist_ok=False)
    prefix = f"let-jev-play-pokemon-{COMMIT}/"
    with ZipFile(source) as archive:
        (runtime / "LICENSE").write_bytes(archive.read(prefix + "LICENSE"))
        for name in SOURCES:
            path = runtime / "source" / (name + ".ts")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(prefix + "src/" + name + ".ts"))
    save(runtime / "sources.json", list(SOURCES))
    subprocess.run(["node", str(RUNTIME), "prepare", str(runtime.resolve())], check=True, timeout=20)
    save(runtime / "manifest.json", {"commit": COMMIT, "source_sha256": SOURCE_SHA256,
                                     "assets": assets(runtime)})


def runtime_lock(source, runtime):
    manifest = read(runtime / "manifest.json")
    files = (Path(__file__), RUNTIME, SHOWDOWN / "package.json")
    if (manifest["commit"] != COMMIT or manifest["source_sha256"] != SOURCE_SHA256 or
            digest(source) != SOURCE_SHA256 or manifest["assets"] != assets(runtime)):
        raise ValueError("The Jev-Poke runtime differs from the reviewed sources")
    return manifest | {"adapter_sha256": {p.name: digest(p) for p in files},
                       "showdown_version": read(SHOWDOWN / "package.json")["version"]}


class JevPokeEngine:
    def __init__(self, runtime):
        self.runtime = runtime.resolve()

    def __enter__(self):
        read_paths = (RUNTIME.resolve(), self.runtime, SHOWDOWN.resolve())
        self.process = subprocess.Popen(
            ["node", "--permission", *(f"--allow-fs-read={p}" for p in read_paths),
             str(read_paths[0]), "run", str(read_paths[1]), str(read_paths[2])],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env={key: os.environ[key] for key in ("SystemRoot", "TEMP", "TMP", "PATH")
                 if key in os.environ},
        )
        self.replies = Queue()
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            if json.loads(self.replies.get(timeout=8.) or "{}").get("kind") == "ready":
                return self
        except (Empty, ValueError):
            pass
        self.__exit__()
        raise RuntimeError("The audited Jev-Poke worker could not initialize")

    def _read(self):
        for line in self.process.stdout:
            self.replies.put(line)
        self.replies.put(None)

    def __exit__(self, *_):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=.5)
        self.process.stdout.close()

    def request(self, data, timeout):
        if self.process.poll() is not None or timeout <= 0.:
            return {}
        try:
            self.process.stdin.write(json.dumps(data) + "\n")
            self.process.stdin.flush()
            reply = self.replies.get(timeout=timeout)
            return json.loads(reply) if reply else {}
        except (BrokenPipeError, Empty, ValueError):
            if self.process.poll() is None:
                self.process.kill()
            return {}


def map_choice(request, chosen, decision):
    def species(number):
        return ident(request["side"]["pokemon"][number - 1]["details"].split(",", 1)[0])

    try:
        if decision.phase == PREVIEW:
            if len(chosen) == 1 and chosen[0]["kind"] == "team":
                order = chosen[0]["order"][:4]
                if len(set(order)) == 4 and all(1 <= n <= 6 for n in order):
                    bring = [species(n) for n in sorted(order)]
                    leads = [species(n) for n in order[:2]]
                    return decision.validate({"type": "select_lineup", "bring": bring, "leads": leads})
            return None
        atoms = {}
        for action in chosen:
            slot = action["slot"] - 1
            kind = action["kind"]
            if slot not in (0, 1) or SLOTS[slot] in atoms:
                return None
            if kind == "move" and action["moveIndex"] > 0 and not action.get("mega"):
                move = request["active"][slot]["moves"][action["moveIndex"] - 1]
                atom = {"type": kind, "move_id": move["id"], "target": int(action.get("target") or 0)}
            elif kind == "switch" and action["teamIndex"] > 0:
                atom = {"type": kind, "species": species(action["teamIndex"])}
            elif kind == "pass":
                atom = {"type": kind}
            else:
                return None
            atoms[SLOTS[slot]] = atom
        # Upstream omits empty slots. The authoritative menu must permit the
        # corresponding pass before we can keep the surviving slot's choice.
        joint = {slot: atoms.get(slot, {"type": "pass"}) for slot in SLOTS}
        return decision.validate({"type": "doubles_turn", **joint})
    except (KeyError, IndexError, TypeError, ValueError):
        return None


class JevPokeCourse:
    needs_proxy_evidence = True
    needs_own_proposals = True
    needs_preview_request = True

    def __init__(self, engine, profiles, service=None, *, reply_seconds=3.):
        self.engine = engine
        self.local = JointPolicy(profiles)
        self.service = service
        self.reply_seconds = reply_seconds
        self.metrics = Counter()

    def __call__(self, decision):
        self.metrics[DRAFT] += 1
        return self.local(decision)

    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase == DRAFT:
            return self(decision)
        self.local.observe(decision)
        phase = decision.phase
        self.metrics[phase] += 1
        started = perf_counter()
        limit = min(self.reply_seconds, (decision.seconds_left or self.reply_seconds) - .25)
        consult = self.service is not None and self.service.available and limit >= 1.
        raw = evidence["own_proxy"]["pivot"]["request"]
        request = raw | {"active": [
            {k: v for k, v in slot.items() if k not in ("canMegaEvo", "canTerastallize")} if slot else None
            for slot in raw["active"]]} if "active" in raw else raw
        result = self.engine.request({"kind": "decision", "seat": seat, "request": request,
                                      "log": evidence["protocol_log"], "consult": consult,
                                      "budgetMs": max(1, int(1_000 * limit))}, min(1.5, limit))
        records = getattr(self.service, "records", ())
        attempt_count = len(records)
        if result.get("kind") == "questions":
            self.metrics["model_questions_" + phase] += 1
            before = perf_counter()
            answers = select_jev(self.service, phase, result["state"], result["questions"],
                                 limit - (before - started) - .25)
            result = self.engine.request({"kind": "answers", "answers": answers,
                                          "latencyMs": (perf_counter() - before) * 1000}, .35)
        choice = map_choice(request, result.get("chosen") or [], decision)
        if len(records) != attempt_count:
            records[-1]["accepted"] = choice is not None and not result["fallback"]
        if choice is None:
            self.metrics["course_fallback_" + phase] += 1
            return self.local(decision)
        source = "upstream_fallback_" if result["fallback"] else "native_model_"
        self.metrics[source + phase] += 1
        self.local.record(decision, choice)
        return choice


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    install(args.source, args.runtime)
