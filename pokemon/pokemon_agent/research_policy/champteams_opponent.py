"""Expose the published ChampTeams Arena policy on reconstructed public hypotheses."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import sys
from threading import Thread
from zipfile import ZipFile

from ..draft_league import save
from ..game import BATTLE, PREVIEW, ident
from ..quicksilver import get_translator
from ..sim import fingerprint
from ..tactics import tactical


SOURCE_COMMIT = "17af6f0fa7d5947e0ceead90412fd6fc1889997a"
SOURCE_SHA256 = "be0fecf1085b4f0fe07b6255830a12974068de54b7f00e0b55d79407a4dfdb9a"
RUNTIME = Path(__file__).with_name("champteams_runtime.cjs")


def install(source, runtime, quicksilver):
    if sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("ChampTeams source archive differs from the audited commit")
    runtime.mkdir(parents=True, exist_ok=False)
    prefix = f"champteams-sim-{SOURCE_COMMIT}/"
    with ZipFile(source) as archive:
        (runtime / "LICENSE").write_bytes(archive.read(prefix + "LICENSE"))
        for name in archive.namelist():
            if not name.startswith(prefix + "src/lib/sim/"):
                continue
            relative = name.removeprefix(prefix + "src/lib/sim/")
            if not relative.endswith(".ts") or not (
                relative.startswith("bot/") or relative in {"engine.ts", "types.ts"}
            ):
                continue
            path = runtime / "source" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
    subprocess.run(["node", str(RUNTIME), "prepare", str(runtime), str(quicksilver / "pokemon/sim/engine.js")],
                   check=True, timeout=20)
    sources = {path.relative_to(runtime).as_posix(): sha256(path.read_bytes()).hexdigest()
               for path in sorted(runtime.rglob("*")) if path.is_file()}
    save(runtime / "manifest.json", {"archive_sha256": SOURCE_SHA256, "commit": SOURCE_COMMIT, "assets": sources})


def load_observer(quicksilver, translator):
    original = sys.path.copy()
    sys.path.insert(0, str(quicksilver))
    try:
        from pokemon import simsearch
        return get_translator(translator), simsearch.build_state
    finally:
        sys.path[:] = original


class ArenaEngine:
    def __init__(self, runtime, quicksilver, bridge=RUNTIME):
        self.runtime = runtime
        self.quicksilver = quicksilver
        self.bridge = bridge
        self.process = None

    def __enter__(self):
        node = shutil.which("node")
        if node is None:
            raise RuntimeError("The ChampTeams policy needs Node 24")
        environment = {key: os.environ[key] for key in ("SystemRoot", "TEMP", "TMP", "PATH") if key in os.environ}
        self.process = subprocess.Popen(
            [node, str(self.bridge), "run", str(self.runtime), str(self.quicksilver / "pokemon/sim/engine.js")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=environment,
        )
        self.replies = Queue()

        def read():
            for line in self.process.stdout:
                self.replies.put(line)
            self.replies.put(None)

        self.reader = Thread(target=read, daemon=True)
        self.reader.start()
        return self

    def __exit__(self, *_):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=.5)
        self.process.stdout.close()

    def action(self, hypothesis, seed, phase):
        return self.request({"state": hypothesis, "seed": seed, "phase": phase})

    def request(self, data):
        if self.process.poll() is not None:
            return {}
        try:
            self.process.stdin.write(json.dumps(data) + "\n")
            self.process.stdin.flush()
            reply = self.replies.get(timeout=2.0)
        except (BrokenPipeError, Empty):
            if self.process.poll() is None:
                self.process.kill()
            return {}
        return json.loads(reply) if reply else {}


class ChampTeamsCourse:
    needs_proxy_evidence = True
    needs_own_proposals = True
    needs_preview_request = True

    def __init__(self, engine, translator, rebuild, cards, profiles):
        self.engine = engine
        self.translator = translator
        self.rebuild = rebuild
        self.cards = cards
        self.indexed = {ident(card["species"]): card for card in cards}
        self.profiles = profiles
        self.metrics = Counter()

    def __call__(self, decision):
        return tactical(decision, card_profiles=self.profiles)

    def preview(self, decision):
        board = decision.observation
        teams = ([self.indexed.get(mon["species"]) for mon in board[field] if mon]
                 for field in ("team", "opponent_team"))
        rosters = list(teams)
        if any(len(team) != 6 or None in team for team in rosters):
            self.metrics["preview_sheet_unavailable"] += 1
            return self(decision)
        state = {"sides": [{"mons": [{"set": card, "hpFrac": 1.} for card in team]} for team in rosters]}
        result = self.engine.action(state, int(fingerprint(board)[:8], 16), PREVIEW)
        chosen = result.get("bring")
        if chosen:
            for legal in decision.actions:
                if set(chosen) == set(legal["bring"]) and chosen[:2] == legal["leads"]:
                    self.metrics["native_preview"] += 1
                    return legal
        self.metrics["preview_projection_fallback"] += 1
        return self(decision)

    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase == PREVIEW:
            return self.preview(decision)
        if decision.phase != BATTLE or len(decision.actions) == 1:
            return self(decision)
        public = evidence["protocol_log"]
        digest = fingerprint(["champteams-course-v1", seat, public])
        name = f"local-champteams-{digest[:16]}"
        actor = evidence["own_proxy"]["pivot"]
        foe = "p2" if seat == "p1" else "p1"
        stage = {"battle_tag": name, "sides": {seat: actor, foe: {}}, "logs": {seat: public}}
        state = self.translator.battle_state(name, stage, seat, 0)
        hypothesis = self.rebuild(state.raw["observation"], self.cards)
        self.metrics["asked"] += 1
        if hypothesis is not None:
            reply = self.engine.action(hypothesis, int(digest[:8], 16), BATTLE)
            slots = reply.get("slots")
            if slots and len(slots) == 2:
                action = {"type": "doubles_turn", "slot_0": slots[0], "slot_1": slots[1]}
                if action in decision.actions:
                    self.metrics["native"] += 1
                    return action
                self.metrics["hypothesis_miss"] += 1
            elif reply.get("error"):
                self.metrics["evaluation_error"] += 1
            else:
                self.metrics["no_reply"] += 1
        else:
            self.metrics["rebuild_unavailable"] += 1
        return self(decision)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--quicksilver", type=Path, required=True)
    args = cli.parse_args()
    install(args.source.resolve(), args.runtime.resolve(), args.quicksilver.resolve())


if __name__ == "__main__":
    main()
