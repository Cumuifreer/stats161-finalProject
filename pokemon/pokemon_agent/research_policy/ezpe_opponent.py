"""Review and run EZPE's outcome scorer with player-view course simulation."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
import subprocess
from zipfile import ZipFile

from ..draft_league import read, save
from ..game import BATTLE
from ..joint import JointPolicy
from ..public_planning import _diverse, _ordered
from ..sim import fingerprint
from ..tactics import tactical_actions
from .terminal_gate_audit import digest


COMMIT = "21ca1f03cae24400d255dbd875320ce1ae036ec9"
SOURCE_SHA256 = "cafdb409bcc78b664b2482537d1ff91dee66773d0a897b34744441c1a08768ee"
RUNTIME = Path(__file__).with_name("ezpe_runtime.cjs")
CALIBRATION = "ezpe-score-course"
OWN_MENU = 7
DRAWS = 3


SIMULATION_GLUE = """
let Dex, toID;
export function configure(simulator) {
  ({ Dex, toID } = simulator);
}
const scoringConfigStore = { get() { throw new Error("Pass the reviewed scorer config explicitly"); } };
export function scoreCourseTurn(battle, ours, theirs, config) {
  const initialState = captureHydratedBattleState(battle);
  const initialHpBySlot = captureActiveHp(battle);
  const offset = battle.log.length;
  battle.makeChoices(ours, theirs);
  const log = battle.log.slice(offset);
  const moveEvents = parseMoveEvents(log);
  const { damageEvents, healingEvents } = parseHpEvents(log, initialHpBySlot);
  const finalState = captureHydratedBattleState(battle);
  const summary = summarizeSingleTurnOutcome(
    log, moveEvents, damageEvents, healingEvents, initialHpBySlot, initialState, finalState);
  const result = {
    formatId: battle.format.id, initialState, finalState, summary, log, moveEvents, damageEvents,
    healingEvents, turn: battle.turn, ended: battle.ended, winner: battle.winner ?? null,
  };
  return scoreSingleTurnOutcome(result, "p1", config).score;
}
"""


def section(source, start, end=None):
    first = source.index(start)
    last = source.index(end, first + len(start)) if end else len(source)
    return source[first:last]


def reviewed_files(source):
    archive = source / "ezpe-source.zip"
    if digest(archive) != SOURCE_SHA256:
        raise ValueError("The EZPE source needs a matching review pin")
    with ZipFile(archive) as z:
        prefix = f"EZPE-{COMMIT}/"
        hydrate = z.read(prefix + "src/sim/showdown-hydrator.ts").decode()
        adapt = z.read(prefix + "src/sim/showdown-adapter.ts").decode()
        score = z.read(prefix + "src/advisor/scoring.ts").decode()
        blocks = (
            section(hydrate, "export function captureHydratedBattleState", "function hydratePokemon"),
            section(hydrate, "function slotForPokemon", "function hydrateSideConditions"),
            section(hydrate, "function summarizeSideConditions", "function emptyBoosts"),
            section(adapt, "function parseMoveEvents"),
            section(score, "export interface ScoredOutcome"),
            SIMULATION_GLUE,
        )
        return {"native-source.ts": "\n".join(blocks).encode(), "LICENSE": z.read(prefix + "LICENSE"),
                "scoring.json": z.read(prefix + "config/scoring.json")}


def install(source, runtime):
    files = reviewed_files(source)
    runtime.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        (runtime / name).write_bytes(content)
    subprocess.run(["node", str(RUNTIME), "prepare", str(runtime)], check=True, timeout=10)
    save(runtime / "manifest.json", {name: digest(runtime / name) for name in (*files, "native.mjs")})


def runtime_lock(source, runtime):
    manifest = read(runtime / "manifest.json")
    files = reviewed_files(source)
    if (set(manifest) != {*files, "native.mjs"} or
            any((runtime / name).read_bytes() != content for name, content in files.items()) or
            any(digest(runtime / name) != expected for name, expected in manifest.items())):
        raise ValueError("EZPE offline assets differ from the reviewed scorer")
    return manifest


class EzpeCourse:
    needs_proxy_evidence = True
    needs_own_proposals = True
    needs_preview_request = False

    def __init__(self, engine, translator, rebuild, cards, profiles):
        self.engine, self.translator, self.rebuild = engine, translator, rebuild
        self.cards, self.joint = cards, JointPolicy(profiles)
        self.metrics = Counter()

    def __call__(self, decision):
        return self.joint(decision)

    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase != BATTLE or len(decision.actions) == 1:
            return self(decision)
        ranked = [action for action, _ in self.joint.rank(decision)]
        local = ranked[0]
        if not all(decision.observation["active"]) or not evidence:
            self.joint.record(decision, local)
            return local
        public = evidence["protocol_log"]
        seed_key = fingerprint([CALIBRATION, seat, public])
        name = f"local-ezpe-{seed_key[:16]}"
        actor = evidence["own_proxy"]["pivot"]
        foe = "p2" if seat == "p1" else "p1"
        stage = {"battle_tag": name, "sides": {seat: actor, foe: {}}, "logs": {seat: public}}
        state = self.translator.battle_state(name, stage, seat, 0)
        hypothesis = self.rebuild(state.raw["observation"], self.cards)
        selected = local
        if hypothesis:
            alternatives = tactical_actions(decision, card_profiles=self.joint.profiles)
            menu = _diverse(_ordered(ranked, alternatives), OWN_MENU)
            rng = Random(seed_key)
            draws = [[rng.randrange(65536) for _ in range(4)] for _ in range(DRAWS)]
            result = self.engine.request({"state": hypothesis, "public_seed": int(seed_key[:8], 16),
                                          "menu": menu, "seeds": draws})
            if result.get("order"):
                selected = menu[result["order"][0]]
                self.metrics["native"] += 1
                self.metrics["evaluated"] += result["evaluated"]
                self.metrics["changed_from_joint"] += selected != local
            elif result.get("error"):
                self.metrics["scoring_error"] += 1
            else:
                self.metrics["empty_projection"] += 1
        else:
            self.metrics["public_projection_unavailable"] += 1
        self.joint.record(decision, selected)
        return decision.validate(selected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--runtime", type=Path, required=True)
    args = cli.parse_args()
    install(args.source, args.runtime)
    print(len(runtime_lock(args.source, args.runtime)), "reviewed offline scorer files")
