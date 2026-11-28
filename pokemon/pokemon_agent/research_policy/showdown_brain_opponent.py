"""Run the pinned Showdown Brain doubles policy on the course's public view."""

import argparse
import ast
from collections import Counter
from functools import cache
from hashlib import sha256
from importlib import import_module
from io import StringIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from ..game import BATTLE, ident
from ..joint import JointPolicy
from ..tactics import SLOTS, tactical
from .vgc_bench_observation import Observation, offline_parser


NAME = "showdown-brain-doubles-course"
COMMIT = "a8b4e1a6828391150b1655b7f40da1ee98e93d46"
SOURCE_SHA256 = "837e588582068cbfeaa892c0be4282f093f516df0f455189d01508ebbb17d5ae"
WHEEL = "lightgbm-4.6.0-py3-none-win_amd64.whl"
WHEEL_SHA256 = "37089ee95664b6550a7189d887dbf098e3eadab03537e411f52c63c121e3ba4b"
PACKAGE = "_showdown_brain"
MODEL = "models/v_model_doubles.txt"
MODULES = ("features", "features_doubles", "heuristics", "transitions",
           "showdown_state", "showdown_state_doubles")
ASSETS = ("game_data.json", "species.json", "tags_final.json", "randbats-sets.json",
          "randbats-sets-ffa.json", "randdoubles-sets.json")


def digest(data):
    return sha256(data).hexdigest()


@cache
def reviewed_files(source):
    archive_path, wheel_path = source / "source.zip", source / WHEEL
    if digest(archive_path.read_bytes()) != SOURCE_SHA256 or digest(wheel_path.read_bytes()) != WHEEL_SHA256:
        raise ValueError("Showdown Brain and LightGBM must match the reviewed sources")
    archive_prefix = f"showdown-brain-{COMMIT}/"
    with ZipFile(archive_path) as archive:
        def read(name):
            return archive.read(archive_prefix + name)

        modules = {module: read(f"src/sb/{module}.py").decode() for module in MODULES}
        features = modules["features"].splitlines()
        features[13:16] = ["DATA = _ASSETS"]
        modules["features"] = "\n".join(features).replace("import os\n", "")
        syntax = ast.parse(read("src/sb/agent_doubles.py"))
        policy = next(node for node in syntax.body if isinstance(node, ast.ClassDef) and node.name == "VsAgentDoubles")
        # Keep upstream EV and action selection. Our offline bridge constructs the
        # instance, so its online Player constructor and optional unpublished prior are omitted.
        policy.body = [node for node in policy.body if getattr(node, "name", None) != "__init__"]
        modules["agent_doubles"] = (
            "import copy\nimport json\nimport math\nimport traceback\n"
            "import numpy as np\n"
            "from poke_env.battle import DoubleBattle\n"
            "from poke_env.player.battle_order import DoubleBattleOrder, PassBattleOrder\n"
            "from sb import features, features_doubles as FD, transitions as T\n"
            "from sb.features import to_id\n"
            "from sb.showdown_state_doubles import battle_to_state_d, _mon_public_d\n"
            "from sb.heuristics import H\n"
            "from sb.course_bridge import Player\n"
            "MAX_CANDIDATES_PER_SLOT = H.doubles_max_candidates\n"
            "SETS_D = None\n"
            + ast.unparse(next(node for node in syntax.body if getattr(node, "name", None) == "_doubles_sets"))
            + "\n\n" + ast.unparse(policy).replace("for m in s if", "for m in sorted(s) if")
        )
        files = {f"assets/{name}": read(f"assets/{name}") for name in ASSETS}
        files.update({name: read(name) for name in (MODEL, "models/v_metrics_doubles.json", "LICENSE")})
    modules["course_bridge"] = (
        "from _vgc_poke_env.player.battle_order import SingleBattleOrder\n"
        "class NoNativeChoice(Exception):\n"
        "    pass\n"
        "class Player:\n"
        "    create_order = staticmethod(SingleBattleOrder)\n"
        "    @staticmethod\n"
        "    def choose_random_doubles_move(battle):\n"
        "        raise NoNativeChoice\n"
        "    choose_random_move = choose_random_doubles_move\n"
    )
    files.update({f"src/{PACKAGE}/{name}.py": body.replace("from sb", f"from {PACKAGE}")
                  .replace("from poke_env", "from _vgc_poke_env").encode() for name, body in modules.items()})
    files[f"src/{PACKAGE}/__init__.py"] = b""
    with ZipFile(wheel_path) as wheel:
        for name in wheel.namelist():
            if name.startswith("lightgbm/") and name.endswith((".py", ".txt", ".dll")):
                files[f"src/{name}"] = wheel.read(name)
        files["LICENSE.lightgbm"] = wheel.read("lightgbm-4.6.0.dist-info/licenses/LICENSE")
    return files


def install(source, runtime):
    files = reviewed_files(source)
    runtime.mkdir(parents=True, exist_ok=False)
    for name, contents in files.items():
        path = runtime / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)


def runtime_lock(source, runtime):
    expected = {name: digest(data) for name, data in reviewed_files(source).items()}
    actual = {path.relative_to(runtime).as_posix(): digest(path.read_bytes())
              for path in runtime.rglob("*") if path.is_file() and "__pycache__" not in path.parts}
    if actual != expected:
        raise ValueError("Showdown Brain offline runtime differs from its reviewed slice")
    return actual


@cache
def load_policy(source, runtime, parser_runtime):
    runtime_lock(source, runtime)
    parser = offline_parser(parser_runtime)
    sys.path.insert(0, str((runtime / "src").resolve()))
    try:
        policy = import_module(f"{PACKAGE}.agent_doubles")
        bridge = import_module(f"{PACKAGE}.course_bridge")
        lightgbm = import_module("lightgbm")
    finally:
        sys.path.pop(0)
    if any(not Path(module.__file__).resolve().is_relative_to(runtime.resolve())
           for module in (policy, bridge, lightgbm)):
        raise ValueError("A different Showdown Brain or LightGBM runtime is loaded")

    # Both bring counts are public course rules. Preserve the trained encoder's
    # feature widths and denominators, while computing remaining from four.
    native_state = policy.battle_to_state_d

    def course_state(battle, switch_counts=None):
        state = native_state(battle, switch_counts)
        for side in state["my"], state["foe"]:
            side["remaining"] = max(0, 4 - side["fainted"])
        return state

    policy.battle_to_state_d = course_state
    policy.features._load()
    policy.T.load()
    model = lightgbm.Booster(model_file=str(runtime / MODEL))
    if (model.num_feature(), model.num_trees()) != (596, 117):
        raise ValueError("Unexpected Showdown Brain doubles value model")

    class Value:
        def predict(self, rows):
            return model.predict(rows, num_threads=1)

    return policy, parser, bridge.NoNativeChoice, Value()


def course_choice(native, actions, parser):
    def command(order):
        payload = order.order
        if isinstance(payload, parser.Move):
            return "move", payload.id, order.move_target
        if isinstance(payload, parser.Pokemon):
            return "switch", ident(payload.species), None
        if payload == "/choose pass":
            return "pass", None, None
        return "unmapped", None, None

    wanted = [command(order) for order in (native.first_order, native.second_order)]
    for action in actions:
        actual = []
        for slot in SLOTS:
            item = action[slot]
            value = ident(item["species"]) if item["type"] == "switch" else item.get("move_id")
            actual.append((item["type"], value, item.get("target")))
        if actual == wanted:
            return action
    return None


class ShowdownBrainCourse:
    needs_proxy_evidence = True
    needs_own_proposals = True
    needs_preview_request = True

    def __init__(self, components, parser_source, parser_runtime, profiles):
        policy, self.parser, self.no_native_choice, value = components
        self.policy = policy.VsAgentDoubles()
        self.policy.v = value
        self.policy.pi2d = None
        self.observation = Observation(parser_source, parser_runtime)
        self.joint = JointPolicy(profiles)
        self.profiles = profiles
        self.metrics = Counter()

    def __call__(self, decision):
        self.metrics[decision.phase] += 1
        return self.joint(decision)

    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase != BATTLE:
            return self(decision)
        self.metrics[decision.phase] += 1
        packet = evidence["own_proxy"]["pivot"] | {"protocol_log": evidence["protocol_log"]}
        self.observation.update(seat, packet, {})
        log = self.policy._log = StringIO()
        switches_before = getattr(self.policy, "_sw", {}).get("my", 0)
        try:
            native = self.policy.choose_move(self.observation.battle)
            choice = course_choice(native, decision.actions, self.parser)
            reason = "native_projection_misses"
        except self.no_native_choice:
            choice, reason = None, "native_empty_choices"
        for entry in log.getvalue().splitlines():
            row = json.loads(entry)
            for slot in ("slot0", "slot1"):
                if {"error", "all_candidates_error"} & row.get(slot, {}).keys():
                    self.metrics["candidate_error_slots"] += 1
        if choice is not None:
            self.metrics["native_choices"] += 1
            return choice
        self.metrics[reason] += 1
        choice = tactical(decision, card_profiles=self.profiles)
        self.policy._sw["my"] = switches_before + sum(choice[slot]["type"] == "switch" for slot in SLOTS)
        return choice


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--runtime", required=True, type=Path)
    args = cli.parse_args()
    install(args.source, args.runtime)
    print(f"Installed {len(runtime_lock(args.source, args.runtime))} reviewed offline files")
