"""Adapt ABRA's published DODUO joint policy to public course decisions."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, Queue
from subprocess import PIPE, Popen, TimeoutExpired
from threading import Thread

from ..draft_league import read
from ..game import BATTLE, ident
from ..joint import JointPolicy
from ..sim import SEATS
from ..tactics import SLOTS
from .vgc_bench_observation import Observation, parser_fingerprints


ABRA = "abra-doduo-course"
BRIDGE = Path(__file__).with_name("abra_engine.cjs")
SOURCE = BRIDGE.with_name("abra_source.json")
SHOWDOWN = BRIDGE.parents[2] / "node_modules" / "pokemon-showdown"
WEATHER = {"RAINDANCE": "RainDance", "SANDSTORM": "Sandstorm", "SUNNYDAY": "SunnyDay",
           "SNOWSCAPE": "Snowscape"}


def fingerprints(source, parser_source, parser_runtime):
    manifest = read(SOURCE)
    files = {name: sha256((source / name).read_bytes()).hexdigest() for name in manifest["files"]}
    if files != manifest["files"]:
        raise ValueError("ABRA source fixture does not match the reviewed files")
    showdown_files = ("package.json", "dist/sim/dex.js", "dist/data/pokedex.js",
                      "dist/data/moves.js", "dist/data/items.js", "dist/data/typechart.js")
    return {"source": manifest["commit"], "license": "MIT", "assets": files, "lineage": "ABRA",
            "adapter": {p.name: sha256(p.read_bytes()).hexdigest() for p in (BRIDGE, SOURCE, Path(__file__))},
            "dex": {name: sha256((SHOWDOWN / name).read_bytes()).hexdigest() for name in showdown_files},
            "parser": parser_fingerprints(parser_source, parser_runtime),
            "draft": "course Joint", "preview": "course Joint",
            "battle": "published DODUO joint policy over course menu, Joint fallback for replacement and projection misses"}


class AbraEngine:
    def __init__(self, source, bridge=BRIDGE):
        self.source = source
        self.bridge = bridge

    def __enter__(self):
        environment = {name: os.environ[name] for name in ("PATH", "SystemRoot", "TEMP", "TMP")
                       if name in os.environ}
        self.worker = Popen(["node", str(self.bridge), str(self.source), str(SHOWDOWN)], stdin=PIPE, stdout=PIPE,
                            text=True, encoding="utf-8", env=environment)
        self.messages = Queue()
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()
        return self

    def _read(self):
        for line in self.worker.stdout:
            self.messages.put(line)
        self.messages.put(None)

    def __exit__(self, *_):
        try:
            self.worker.stdin.close()
        except OSError:
            pass
        try:
            self.worker.wait(timeout=1)
        except TimeoutExpired:
            if self.worker.poll() is None:
                self.worker.kill()
            self.worker.wait()
        self.reader.join(timeout=1)
        self.worker.stdout.close()

    def rank(self, row, seat, actions, timeout):
        if self.worker.poll() is not None:
            return {"error": "ABRA worker exited"}
        try:
            self.worker.stdin.write(json.dumps(dict(row=row, seat=seat, actions=actions)) + "\n")
            self.worker.stdin.flush()
            response = self.messages.get(timeout=timeout)
        except (BrokenPipeError, Empty):
            # An outstanding reply cannot be confused with the following turn.
            if self.worker.poll() is None:
                self.worker.kill()
            return {"error": "ABRA worker response timed out or was interrupted"}
        return json.loads(response) if response else {"error": "ABRA worker closed its output"}


def species_index(names, mon):
    if mon is None:
        return None
    if mon.species in names:
        return names.index(mon.species)
    return names.index(mon.base_species) if mon.base_species in names else None


def sheet(names, catalog):
    return [dict(species=name, species_id=name, moves=catalog.get(name, {}).get("moves", []),
                 item=catalog.get(name, {}).get("item", "")) for name in names]


def mon_state(index, name, actual):
    if actual is None:
        return dict(i=index, species=name, seen=False, fnt=False)
    flags = {effect.name for effect in actual.effects}
    vol = {name: 1 for name in ("Taunt", "Encore", "Substitute", "confusion") if name.upper() in flags}
    if any(effect.startswith("PERISH") for effect in flags):
        vol["perish"] = 1
    return dict(i=index, species=actual.species, seen=True, fnt=actual.fainted, hp=actual.current_hp_fraction,
                max=1, item=actual.item or "", status=actual.status.name.lower() if actual.status else "",
                boosts=dict(actual.boosts), vol=vol)


def pack_side(names, team, active, conditions):
    known = {species_index(names, member): member for member in team}
    mons = [mon_state(index, name, known.get(index)) for index, name in enumerate(names)]
    return dict(active=[species_index(names, mon) for mon in active], mons=mons, mega_used=True,
                conditions={condition.name.replace("_", " ").title(): True for condition in conditions})


class AbraCourse:
    needs_proxy_evidence = True
    needs_own_proposals = True

    def __init__(self, engine, parser_source, parser_runtime, cards, profiles):
        self.engine = engine
        self.parser = Observation(parser_source, parser_runtime)
        self.policy = JointPolicy(profiles)
        self.catalog = {ident(card["species"]): card for card in cards}
        self.turns = []
        self.metrics = Counter()

    def __call__(self, decision):
        self.metrics[decision.phase] += 1
        return self.policy(decision)

    def observe_row(self, seat, evidence):
        packet = evidence["own_proxy"]["pivot"] | {"protocol_log": evidence["protocol_log"]}
        self.parser.update(seat, packet, {})
        battle = self.parser.battle
        names = [self.parser.own_species[mon["ident"]] for mon in packet["preview_request"]["side"]["pokemon"]]
        opp_names = [mon.species for mon in battle.teampreview_opponent_team]
        enemy = "p2" if seat == "p1" else "p1"
        ours = pack_side(names, battle.team.values(), battle.active_pokemon, battle.side_conditions)
        theirs = pack_side(opp_names, battle.opponent_team.values(), battle.opponent_active_pokemon,
                           battle.opponent_side_conditions)
        brought = [names.index(self.parser.own_species[mon["ident"]])
                   for mon in packet["request"]["side"]["pokemon"]]
        seen = [mon["i"] for mon in theirs["mons"] if mon["seen"]]
        opponent_sheet = sheet([mon["species"] for mon in theirs["mons"]], self.catalog)
        fields = [field.name.replace("_", " ").title() for field in battle.fields]
        weather = WEATHER.get(next((weather.name for weather in battle.weather), ""))
        terrain = next((field for field in fields if field.endswith(" Terrain")), None)
        state = dict(sides={seat: ours, enemy: theirs}, weather={"name": weather}, terrain={"name": terrain},
                     pseudo=dict.fromkeys(fields, 1))
        turn = dict(n=battle.turn, state=state, actions={side: {} for side in SEATS})
        game = dict(sheets={seat: sheet(names, self.catalog), enemy: opponent_sheet},
                    teamsize=dict.fromkeys(SEATS, 4), brought_seen={seat: brought, enemy: seen})
        return game, turn, any(battle.force_switch)

    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase != BATTLE:
            return self(decision)
        self.metrics[BATTLE] += 1
        self.policy.observe(decision)
        game, turn, replacement = self.observe_row(seat, evidence)
        if replacement:
            self.metrics["replacement_fallback"] += 1
            return self.policy(decision)
        if self.turns and self.turns[-1]["n"] >= turn["n"]:
            self.turns.pop()
        choice = decision.actions[0] if len(decision.actions) == 1 else None
        if choice is not None:
            self.metrics["forced"] += 1
        elif (limit := min(2., (2.5 if decision.seconds_left is None else decision.seconds_left) - .25)) > 0:
            response = self.engine.rank({"game": game, "turns": [*self.turns, turn]}, seat, decision.actions, limit)
            if (index := response.get("selected")) is not None:
                choice = decision.actions[index]
                self.metrics["native"] += 1
                self.metrics["changed_from_mag"] += index != response.get("factorized")
            self.metrics["worker_errors"] += "error" in response
            self.metrics["legal_actions_mapped"] += response.get("mapped", 0)
            self.metrics["legal_actions_total"] += len(decision.actions)
        if choice is None:
            self.metrics["projection_fallback"] += 1
            choice = self.policy(decision)
        active = turn["state"]["sides"][seat]["active"]
        turn["actions"][seat] = {letter: dict(kind="move", move=choice[slot]["move_id"], mon=index)
                                 for letter, slot, index in zip("ab", SLOTS, active, strict=True)
                                 if choice[slot]["type"] == "move"}
        self.turns.append(turn)
        self.policy.record(decision, choice)
        return choice
