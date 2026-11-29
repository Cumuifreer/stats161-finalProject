"""Run the reviewed Champions Lab Preview and Battle policies on course Gen 9 inputs."""

import argparse
from hashlib import sha1, sha256, sha512
import json
from pathlib import Path, PurePosixPath
import re
from tarfile import open as open_tar

from ..draft_league import read, save
from ..game import BATTLE, PREVIEW
from ..planning_preview import resolve_species
from ..sim import fingerprint
from .champteams_opponent import ChampTeamsCourse


FAST = "champions-lab-fast-course"
SEARCH = "champions-lab-search-course"
NAMES = (FAST, SEARCH)
COMMIT = "09d59984631dd2a45fb21700970c65ee24cf7d0f"
BRIDGE = Path(__file__).with_name("champions_lab_worker.cjs")
CALC_SHA = "acd91d615fd9188ba0c43fa16651dd0da64b7463d84489be01a305335f17d93d8f7fc8e9baeae8f5aa1e89a661e75cdc451e2d3773518d23e81176796434eeb8"
NOTICE = "a13eb0ec179c0e70de7d0b6a419b7046b36be3dc"
FILES = {
    "LICENSE": "fa9abc13416b7cb9a299ffec66f279c69fec5786193e3607b4450100550bf1e2",
    "src/engine/calc.ts": "36633001d5db6b3867a5f24ccac0c5417649e76e16c7bea5e412bcead177f15b",
    "src/engine/dex.ts": "cc33714bc33104f8f3a94b07d79e8095e1a5a6601e0dca2b099a832aebff60c5",
    "src/engine/game.ts": "ab1f01a4753ce4ea68d4009b8a00668601fa7bbae96283798e869c1df567cc49",
    "src/engine/priors.ts": "5da134c83c6166d38cdd83371e3797ca609ad8cecac649e8736598bfdd43d79f",
    "src/engine/stats.ts": "fd425155bf2df5dae53bd202d04d32db3f2cd63d8ff5b61a1e022ac28df7a4bc",
    "src/engine/view.ts": "cd1eeba6d3b02b6973f6b9cbcb6813b5cd8ec40d28a491aecfb6c61b0b4504b6",
    "src/engine/types.ts": "57fc4bed273607094097d33e7663feeb462650869eefd4e0ac3fffef01a6ac68",
    "src/engine/policy/actions.ts": "0e6bd7cb9abef384f4368645dfba99658a2aee70cf87e05ad2738b3b6d74131c",
    "src/engine/policy/heuristic.ts": "cb60970b52e7371956a7c047b36a98e2d72904bdc4be9953aaa1587839deb28b",
    "src/engine/policy/model.ts": "859481d1c042177f8b204da025ba4334244447a0383a158d9b47fba493ecfee2",
    "src/engine/policy/preview.ts": "9a254711e3ccb6d0d56afa56bbbadbab6dbe25f8c94b7431d82b4479e21a49a5",
    "src/engine/policy/search.ts": "336df7dd713c83709f3dbd57fdac1c6fca190d1992b360a8b0b8525cf34c189e",
}


def changed(raw, pairs):
    for old, new in pairs:
        if raw.count(old) != 1:
            raise ValueError("The course rule conversion did not match the audited code")
        raw = raw.replace(old, new)
    return raw


def prepared(source):
    files = {}
    for name, digest in FILES.items():
        data = (source / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Upstream source changed: {name}")
        files[name] = data
    archive = source / "calc-0.12.0.tgz"
    notice = (source / "LICENSE-smogon-calc").read_bytes()
    if (sha512(archive.read_bytes()).hexdigest() != CALC_SHA
            or sha1(f"blob {len(notice)}\0".encode() + notice).hexdigest() != NOTICE):
        raise ValueError("The Gen 9 calculator or its MIT notice changed")
    with open_tar(archive) as tar:
        descriptor = json.load(tar.extractfile("package/package.json"))
        if (descriptor["name"], descriptor["version"], descriptor["main"]) != ("@smogon/calc", "0.12.0", "dist/index.js"):
            raise ValueError("Unexpected calculator manifest")
        for member in tar.getmembers():
            entry = PurePosixPath(member.name)
            if not member.isfile() or entry.parts[:2] != ("package", "dist") or entry.suffix != ".js":
                continue
            if set(entry.parts) & {"test", "tests", "__tests__"}:
                continue
            if ".." in entry.parts or ":" in member.name or "\\" in member.name:
                raise ValueError("Unsafe dependency path")
            files["calc/" + "/".join(entry.parts[1:])] = tar.extractfile(member).read()
    files.update({"LICENSE-smogon-calc": notice, "package.json": b'{"type":"module"}\n',
                  "calc/package.json": b'{"type":"commonjs"}\n',
                  "src/engine/vendor.ts": b"export const {PS, CALC} = globalThis.championsLabCourse;\n",
                  "src/engine/pins.ts": b"export const FORMAT_ID = 'gen9vgc2025regi';\n"})
    calc = "src/engine/calc.ts"
    files[calc] = changed(files[calc], [
        (b"Generations.get(0)", b"Generations.get(9)"),
        (b"level: 50, nature:", b"level: m.set.level ?? 50, ivs: {...m.set.ivs}, nature:"),
        (b"${m.species}|${s.nature}|", b"${m.species}|${s.nature}|${s.level ?? 50}|${JSON.stringify(s.ivs)}|"),
    ])
    view = "src/engine/view.ts"
    files[view] = changed(files[view], [
        (b"gender: s.gender, level: 50,", b"gender: s.gender, level: s.level ?? 50, ivs: {...s.ivs},"),
        (b"const base = dexSpecies.baseStats[k], sp = set.evs[k] || 0;\n\t\tif (k === 'hp') { out.hp = base + sp + 75; continue; }\n\t\tconst raw = base + sp + 20;",
         b"const level = set.level ?? 50;\n\t\tconst base = Math.floor((2 * dexSpecies.baseStats[k] + (set.ivs?.[k] ?? 31) + Math.floor((set.evs[k] || 0) / 4)) * level / 100);\n\t\tif (k === 'hp') { out.hp = base + level + 10; continue; }\n\t\tconst raw = base + 5;"),
    ])
    types = "src/engine/types.ts"
    files[types] = changed(files[types], [(b"evs: StatTable;\n\tgender", b"evs: StatTable;\n\tivs?: StatTable;\n\tgender")])
    preview = "src/engine/policy/preview.ts"
    files[preview] = changed(files[preview], [
        (b"const withEvs = oppSide ? {...set, evs: ruleSpread(dex, set.species, set, natures.get(toID(set.nature)))} : set;",
         b"const withEvs = set; // Both selected course rosters refer to the same public card catalog."),
    ])
    return files


def install(source, runtime):
    files = prepared(source)
    runtime.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = runtime / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def source_lock(source, runtime, quicksilver, ace_trainer, mode):
    expected = {name: sha256(data).hexdigest() for name, data in prepared(source).items()}
    actual = {p.relative_to(runtime).as_posix(): sha256(p.read_bytes()).hexdigest()
              for p in runtime.rglob("*") if p.is_file()}
    if expected != actual:
        raise ValueError("The isolated Champions Lab runtime differs from the audited rules adapter")
    pokemon = quicksilver / "pokemon"
    package = pokemon / "sim/node_modules/@pkmn/sim"
    files = (Path(__file__), BRIDGE, Path(__file__).with_name("champteams_opponent.py"),
             ace_trainer / "sim/translate.py", *(pokemon / f"{name}.py" for name in ("simsearch", "observation", "actions", "dex")),
             pokemon / "sim/engine.js", package / "package.json",
             *(package / f"build/cjs/sim/{name}.js" for name in ("index", "battle", "pokemon", "side", "prng")))
    return {"source": COMMIT, "lineage": "Champions Lab", "license": "MIT", "calc_integrity_sha512": CALC_SHA,
            "runtime": actual, "implementation": {str(p): sha256(p.read_bytes()).hexdigest() for p in files},
            "draft": "course Tactical", "preview": "upstream 15x15 bring equilibrium on the public course catalog",
            "battle": "upstream heuristic or 4x3 bounded public-hypothesis search with Gen 9 mechanics", "mode": mode}


class ChampionsLabCourse(ChampTeamsCourse):
    def __init__(self, engine, translator, rebuild, cards, profiles, mode):
        super().__init__(engine, translator, rebuild, cards, profiles)
        self.mode = mode

    def preview(self, decision):
        board = decision.observation
        names = [[resolve_species(mon["species"], self.indexed) for mon in board[field]]
                 for field in ("team", "opponent_team")]
        if any(len(side) != 6 or any(name not in self.indexed for name in side) for side in names):
            self.metrics["preview_sheet_unavailable"] += 1
            return self(decision)
        state = {"sides": [{"mons": [{"set": self.indexed[name]} for name in side]} for side in names]}
        result = self.engine.action(state, int(fingerprint(board)[:8], 16), PREVIEW)
        choice = result.get("bring")
        if choice:
            for action in decision.actions:
                if set(choice) == set(action["bring"]) and choice[:2] == action["leads"]:
                    self.metrics["native_preview"] += 1
                    return action
        self.metrics["preview_projection_fallback"] += 1
        return self(decision)

    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase == PREVIEW:
            return self.preview(decision)
        if decision.phase != BATTLE or len(decision.actions) == 1:
            return self(decision)
        public = evidence["protocol_log"]
        key = fingerprint(["champions-lab-course-v1", seat, public])
        tag = f"local-champions-lab-{key[:16]}"
        other = "p2" if seat == "p1" else "p1"
        packet = evidence["own_proxy"]["pivot"]
        stage = {"battle_tag": tag, "sides": {seat: packet, other: {}}, "logs": {seat: public}}
        state = self.translator.battle_state(tag, stage, seat, 0)
        self.metrics["asked"] += 1
        hypothetical = self.rebuild(state.raw["observation"], self.cards)
        if hypothetical is None:
            self.metrics["rebuild_unavailable"] += 1
            return self(decision)
        request = packet["request"]
        if "forceSwitch" in request:
            hypothetical["forceSwitch"]["ours"] = request["forceSwitch"]
        elif "active" in request:
            hypothetical["forceSwitch"] = {"ours": [False, False], "theirs": [False, False]}
        # Switch and drag details identify only previously revealed opponents.
        seen = {line.split("|", 4)[3].split(",", 1)[0] for line in public
                if re.match(rf"^\|(switch|drag|replace)\|{other}[ab]:[^|]*\|[^|]+\|", line)}
        response = self.engine.request({"state": hypothetical, "seed": int(key[:8], 16), "phase": BATTLE,
                                       "mode": self.mode, "seen": sorted(seen), "legal": decision.actions})
        self.metrics["worker_errors"] += "error" in response
        self.metrics["synthetic_request_unavailable"] += bool(response.get("unavailable"))
        self.metrics["searched"] += bool(response.get("searched"))
        if (choice := response.get("index")) is not None and 0 <= choice < len(decision.actions):
            self.metrics["native"] += 1
            self.metrics["changed_by_search"] += bool(response.get("changed"))
            return decision.actions[choice]
        self.metrics["projection_fallback"] += 1
        return self(decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    args = parser.parse_args()
    install(args.source, args.runtime)
