"""Decode the public Showdown stream into the fixed VGC-Bench observation layout."""

import argparse
from functools import cache
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from ..draft_league import read, save
from ..game import ident
from .vgc_bench_checkpoint import INDEX_OFFSET, TEAM_TOKENS, TOKEN_FIELDS


POKE_ENV_SOURCE = "379a04628e42b2a2c94790c0788204b652f7ae1b"
POKE_ENV_SHA256 = "5b9f0ae2e655e7cddbc4e7aac663a51536f8df6dbd51a0c45cb3fdb3d5f6e4ac"
PARSER_PACKAGE = "_vgc_poke_env"
MODULES = (
    "battle/__init__.py", "battle/abstract_battle.py", "battle/battle.py", "battle/double_battle.py",
    "battle/effect.py", "battle/field.py", "battle/move.py", "battle/move_category.py", "battle/pokemon.py",
    "battle/pokemon_gender.py", "battle/pokemon_type.py", "battle/side_condition.py", "battle/status.py",
    "battle/target.py", "battle/weather.py", "battle/z_crystal.py", "data/__init__.py", "data/gen_data.py",
    "data/normalize.py", "data/replay_template.py", "exceptions.py", "player/battle_order.py", "stats.py",
    "teambuilder/teambuilder_pokemon.py",
)
TABLES = (
    "data/static/moves/gen9moves.json", "data/static/pokedex/gen9pokedex.json",
    "data/static/typechart/gen9typechart.json", "data/static/natures.json", "data/static/learnset.json",
)
ENTRIES = ("__init__.py", "player/__init__.py", "teambuilder/__init__.py")
VOCABULARY = {
    "abilities": ("c6110d7963365d44d5741b204df8a92aa543db1d2a20a6e96233815c96d09d68", 322),
    "items": ("0bdc97131a61608de77cc1de8e4142d39561895d9cfc796d9f6a1fb576624c9b", 586),
    "moves": ("f0cb56065ec93cdf028f4ca187df0b9943a25a75812cd8a89d2c90e2ce24373e", 955),
}


@cache
def parser_sources(archive_path):
    if sha256(archive_path.read_bytes()).hexdigest() != POKE_ENV_SHA256:
        raise ValueError("The offline parser source archive does not match the reviewed version")
    with ZipFile(archive_path) as archive:
        prefix = f"poke-env-{POKE_ENV_SOURCE}/"
        root = prefix + "src/poke_env/"
        files = {p: archive.read(root + p).replace(b"poke_env.", b"_vgc_poke_env.") for p in MODULES}
        # The parser uses only loads. The compatible standard library implementation
        # does not pull in the upstream project's networking or RL dependencies.
        files["data/gen_data.py"] = files["data/gen_data.py"].replace(b"import orjson", b"import json as orjson")
        files.update({p: archive.read(root + p) for p in TABLES})
        files["data/static/replay_template.html"] = archive.read(root + "data/static/replay_template.html")
        files["LICENSE"] = archive.read(prefix + "LICENSE")
    files.update({path: b"" for path in ENTRIES})
    return files


def install_parser(archive_path, destination):
    files = parser_sources(archive_path)
    destination.mkdir(parents=True, exist_ok=False)
    for relative, content in files.items():
        path = destination / PARSER_PACKAGE / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    save(destination / "manifest.json", {"commit": POKE_ENV_SOURCE, "sha256": POKE_ENV_SHA256,
         "files": {name: sha256(content).hexdigest() for name, content in files.items()}})


def parser_fingerprints(source_dir, runtime):
    files = parser_sources(source_dir / "poke-env-379a046-source.zip")
    package = runtime.resolve() / PARSER_PACKAGE
    expected = {name: sha256(content).hexdigest() for name, content in files.items()}
    found = {path.relative_to(package).as_posix(): sha256(path.read_bytes()).hexdigest()
             for path in package.rglob("*") if path.is_file() and "__pycache__" not in path.parts}
    if found != expected:
        raise ValueError("The offline parser files differ from the reviewed slice")
    for name, (digest, _) in VOCABULARY.items():
        if sha256((source_dir / f"{name}.json").read_bytes()).hexdigest() != digest:
            raise ValueError(f"Published {name} vocabulary hash differs")
    return {"archive": POKE_ENV_SHA256, "parser_files": found, "vocabulary": {
        name: value[0] for name, value in VOCABULARY.items()}}


@cache
def offline_parser(runtime):
    package = runtime.resolve() / PARSER_PACKAGE
    sys.path.insert(0, str(runtime.resolve()))
    try:
        module = import_module(f"{PARSER_PACKAGE}.battle")
    finally:
        sys.path.pop(0)
    if Path(module.__file__).parent.parent != package:
        raise RuntimeError("An unauthorized offline parser is already loaded")
    return module


class Observation:
    """Build actor tokens from one player's own request and public protocol only."""

    def __init__(self, source_dir, runtime):
        self.api = offline_parser(runtime)
        self.builder = import_module(f"{PARSER_PACKAGE}.teambuilder.teambuilder_pokemon").TeambuilderPokemon
        self.vocab = {}
        for name, (_, size) in VOCABULARY.items():
            entries = read(source_dir / f"{name}.json")
            if len(entries) != size or len(set(entries)) != size:
                raise ValueError(f"Invalid {name} vocabulary")
            self.vocab[name] = {value: i for i, value in enumerate(entries)}
        api = self.api
        self.move_width = len(api.MoveCategory) + len(api.Target) + len(api.PokemonType) + 12
        if len(api.Weather) + len(api.Field) + len(api.SideCondition) + 9 != INDEX_OFFSET:
            raise ValueError("Parser encodings do not match actor indices")
        self.battle = None
        self.processed = 0
        self.unknown = 0
        self.own_species = {}
        self.sheet_cards = 0

    def _id(self, vocab, key):
        index = self.vocab[vocab].get(key)
        if index is None:
            self.unknown += 1
            return 0
        return index

    def _move(self, move):
        api = self.api
        return [
            move.base_power / 250, move.accuracy / 100,
            *(c == move.category for c in api.MoveCategory), *(target == move.target for target in api.Target),
            (move.priority + 7) / 12, move.crit_ratio, move.drain, float(move.force_switch), move.recoil,
            move.self_destruct is not None, move.self_switch is not False, move.max_pp / 64,
            move.current_pp / move.max_pp, move.is_last_used, *(kind == move.type for kind in api.PokemonType),
        ]

    def _pokemon(self, pokemon, position, active, opposing):
        api = self.api
        moves = list(pokemon.moves.values())[-4:]
        features = [number for move in moves for number in self._move(move)]
        stats = [-1.] * 6 if opposing else [stat / 255 for stat in pokemon.stats.values() if stat is not None]
        if len(stats) != 6:
            raise ValueError("Own stats were missing from the private request")
        return [
            self._id("abilities", pokemon.ability or "null"), self._id("items", pokemon.item or "null"),
            *(self._id("moves", move.id) for move in moves), *([0] * (4 - len(moves))),
            *features, *([0.] * (self.move_width * (4 - len(moves)))),
            *(kind in pokemon.base_types for kind in api.PokemonType),
            *(kind == pokemon.tera_type for kind in api.PokemonType),
            *(stat / 255 for stat in pokemon.base_stats.values()), *stats,
            *(gender == pokemon.gender for gender in api.PokemonGender), pokemon.weight / 1000,
            pokemon.current_hp_fraction, pokemon.revealed, pokemon.selected_in_teampreview,
            *(status == pokemon.status for status in api.Status), pokemon.status_counter / 16,
            *(boost / 6 for boost in pokemon.boosts.values()),
            *(min(pokemon.effects[effect], 8) / 8 if effect in pokemon.effects else 0 for effect in api.Effect),
            pokemon.first_turn, pokemon.protect_counter / 5, pokemon.must_recharge, pokemon.preparing,
            pokemon.is_dynamaxed, pokemon.is_terastallized, pokemon is active[0], pokemon is active[1],
            *(position == index for index in range(6)), opposing,
        ]

    def _side(self, conditions, opposing):
        values = []
        for condition in self.api.SideCondition:
            if condition not in conditions:
                values.append(0.)
                continue
            value = conditions[condition]
            values.append({"STEALTH_ROCK": 1., "TOXIC_SPIKES": value / 2, "SPIKES": value / 3}.get(
                condition.name, min(self.battle.turn - value, 8) / 8))
        # All four gimmicks are disabled in the course. Rating follows the
        # publisher's fixed own rating and masked opponent rating at inference.
        return [*values, 0., 0., 0., 0., float(not opposing)]

    def update(self, seat, packet, public_cards):
        request = packet["request"]
        if request["side"]["id"] != seat or packet["preview_request"]["side"]["id"] != seat:
            raise ValueError("The BC parser requires requests belonging to the acting seat")
        if self.battle is None:
            self.battle = self.api.DoubleBattle("local-course", seat, None, 9)
            self.battle.parse_request(packet["preview_request"])
            self.own_species.update((mon["ident"], ident(mon["details"].split(",", 1)[0]))
                                    for mon in packet["preview_request"]["side"]["pokemon"])
        battle = self.battle
        log = packet["protocol_log"]
        if len(log) < self.processed:
            raise ValueError("Public protocol history was truncated")
        for line in log[self.processed:]:
            if line.startswith("|") and line != "|":
                event = line.split("|")
                battle.parse_message(event)
                if event[1] == "teampreview" and public_cards:
                    self._open_sheet(seat, public_cards)
                elif event[1] == "teamsize" and self.sheet_cards and event[2] != seat:
                    # The protocol now reports the bring count. The parser still
                    # holds the full public sheet, including up to two unselected cards.
                    battle._team_size[event[2]] = max(6, battle._team_size[event[2]])
        self.processed = len(log)
        battle.parse_request(request)
        for mon in request["side"]["pokemon"]:
            self.own_species[mon["ident"]] = ident(mon["details"].split(",", 1)[0])
            if not request.get("teamPreview"):
                battle.team[mon["ident"]]._selected_in_teampreview = True

    def _open_sheet(self, seat, cards):
        role = "p2" if seat == "p1" else "p1"
        for preview in self.battle.teampreview_opponent_team:
            details = preview._last_details
            display = details.split(",", 1)[0]
            if (card := cards.get(ident(display))) is None:
                continue
            # Preview supplies the visible species. The fixed public catalog
            # supplies its sheet. Selection of four is still undisclosed.
            mon = self.battle.get_pokemon(f"{role}: {display}", details=details)
            mon._update_from_teambuilder(self.builder(species=display, ability=card["ability"],
                                         item=card["item"], moves=card["moves"]))
            self.sheet_cards += 1

    def encode(self):
        battle = self.battle
        global_state = [
            *(min(battle.turn - battle.weather[weather], 8) / 8 if weather in battle.weather else 0
              for weather in self.api.Weather),
            *(min(battle.turn - battle.fields[field], 8) / 8 if field in battle.fields else 0
              for field in self.api.Field),
            0., battle.teampreview, battle.reviving, battle.commanding,
        ]
        rows = []
        team_slots = (
            (battle.team, battle.active_pokemon, battle.side_conditions, False),
            (battle.opponent_team, battle.opponent_active_pokemon, battle.opponent_side_conditions, True),
        )
        for team, active, conditions, opposed in team_slots:
            common = global_state + self._side(conditions, opposed)
            mons = [self._pokemon(mon, i, active, opposed) for i, mon in enumerate(team.values())]
            rows.extend(common + mon for mon in mons)
            rows.extend(common + [0.] * (TOKEN_FIELDS - INDEX_OFFSET) for _ in range(6 - len(mons)))
        array = np.asarray(rows, dtype=np.float32)
        if array.shape != (TEAM_TOKENS, TOKEN_FIELDS):
            raise ValueError(f"Unexpected BC observation size {array.shape}")
        return array, [self.own_species[key] for key in battle.team], [
            [move.id for move in mon.moves.values()][:4] if mon is not None else []
            for mon in battle.active_pokemon]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    if not args.runtime.exists():
        install_parser(args.source / "poke-env-379a046-source.zip", args.runtime)
    print(f"Verified {len(parser_fingerprints(args.source, args.runtime)['parser_files'])} offline parser files")


if __name__ == "__main__":
    main()
