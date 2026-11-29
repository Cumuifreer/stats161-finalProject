"""Run the pinned RotomAI VGC actor from an offline, player-view adapter."""

import argparse
import ast
from collections import Counter
from functools import cache
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys
from zipfile import ZipFile

import torch

from ..game import BATTLE, DRAFT, PREVIEW, ident
from ..tactics import SLOTS, tactical
from .vgc_bench_observation import Observation, offline_parser


COMMIT = "3cdc430f815b51fdaa12f3dd619b94fb8028896c"
SOURCE_SHA256 = "6f6e5588f8601bca8d961e1fb408da905de62c8f2c9570d7f5726f87a76198bf"
WEIGHTS = {
    "bc": ("doubles_bc_vgc_v2.pt", 3016386, "dda7ba91b71930291e28d5fc2cb980adf50bd4bb6e5cdbd101c0c1405acacbd1"),
    "awr": ("doubles_offrl_vgc_v2.pt", 3016547, "28d539e554869e68a383f5fb3fbeec92f81e9a36eb27e5f398f0ab28fa843dbb"),
}
PACKAGE = "_rotomai"
PASSTHROUGH = ("engine/damage.py", "features/encoder.py", "features/doubles_encoder.py",
               "model/entity_transformer.py", "agents/teampreview.py")
ENTRIES = ("__init__.py", "engine/__init__.py", "features/__init__.py",
           "model/__init__.py", "agents/__init__.py")
VOCAB = "features/data/vocab_gen9.json"
SLOT_ACTIONS = 107


def hash_bytes(data):
    return sha256(data).hexdigest()


def source_members(archive_path):
    if hash_bytes(archive_path.read_bytes()) != SOURCE_SHA256:
        raise ValueError("RotomAI source differs from the reviewed archive")
    with ZipFile(archive_path) as archive:
        def source(name):
            return archive.read(f"RotomAI-{COMMIT}/lategame/{name}").decode("utf-8")

        def functions(name, only):
            tree = ast.parse(source(name))
            selected = [node for node in tree.body if getattr(node, "name", "") in only]
            if {node.name for node in selected} != set(only):
                raise ValueError("Missing reviewed upstream definitions")
            return ast.unparse(ast.Module(body=selected, type_ignores=[]))

        files = {path: source(path) for path in PASSTHROUGH}
        files["features/action_space.py"] = (
            "from __future__ import annotations\nGEN9_ACTION_SPACE_SIZE = 26\n"
            + functions("features/action_space.py", ["canonical_moves"])
        )
        vocabulary = source("features/vocab.py").partition("def build_vocab(")[0]
        files["features/vocab.py"] = vocabulary.replace("import subprocess\n", "").replace(
            "from poke_env import to_id_str\n", "")
        files["features/doubles_action_space.py"] = (
            "from __future__ import annotations\nfrom lategame.features.action_space import canonical_moves\n"
            + functions("features/doubles_action_space.py", ["_canonical_slot_moves"])
        )
        # The review is limited to inference and fixed JSON. Constructors for
        # network clients, training commands, and the upstream torch loader are omitted.
        adapted = {f"{PACKAGE}/{path}": (text.replace("from lategame", f"from {PACKAGE}")
                                         .replace("from poke_env", "from _vgc_poke_env")).encode("utf-8")
                   for path, text in files.items()}
        adapted.update({f"{PACKAGE}/{path}": b"" for path in ENTRIES})
        adapted[f"{PACKAGE}/{VOCAB}"] = source(VOCAB).encode("utf-8")
        adapted[f"{PACKAGE}/LICENSE"] = archive.read(f"RotomAI-{COMMIT}/LICENSE")
    return adapted


def install(source, runtime):
    if runtime.exists():
        raise ValueError("Use a fresh RotomAI runtime directory")
    for relative, data in source_members(source / "rotomai-source.zip").items():
        path = runtime / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def runtime_fingerprints(source, runtime):
    files = source_members(source / "rotomai-source.zip")
    actual = {file.relative_to(runtime).as_posix(): hash_bytes(file.read_bytes())
              for file in runtime.rglob("*") if file.is_file()}
    if actual != {name: hash_bytes(data) for name, data in files.items()}:
        raise ValueError("RotomAI offline runtime differs from the reviewed files")
    return actual


def load_weight_data(source, arm):
    name, size, digest = WEIGHTS[arm]
    path = source / name
    if path.stat().st_size != size or hash_bytes(path.read_bytes()) != digest:
        raise ValueError("RotomAI checkpoint does not match the published manifest")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    tensors = checkpoint["state_dict"]
    if len(tensors) != 69 or not all(isinstance(name, str) and isinstance(value, torch.Tensor)
                                    and value.dtype == torch.float32 and torch.isfinite(value).all()
                                    for name, value in tensors.items()):
        raise ValueError("Unexpected checkpoint state")
    if (checkpoint["model_type"], checkpoint["input_dim"], checkpoint["n_actions"], checkpoint["n_bins"],
            checkpoint["arch"]) != ("entity_transformer", 888, 214, 51, {
                "d_model": 128, "n_layers": 2, "n_heads": 4, "ff_dim": 256,
                "id_embed": True, "id_embed_dim": 32, "id_embed_init": "random"}):
        raise ValueError("Unexpected RotomAI VGC architecture")
    return checkpoint


@cache
def components(source, runtime, parser_runtime):
    runtime_fingerprints(source, runtime)
    offline_parser(parser_runtime)
    sys.path.insert(0, str(runtime.resolve()))
    try:
        names = ("features.doubles_encoder", "features.doubles_action_space",
                 "model.entity_transformer", "agents.teampreview")
        modules = tuple(import_module(f"{PACKAGE}.{name}") for name in names)
    finally:
        sys.path.pop(0)
    if any(not Path(module.__file__).resolve().is_relative_to(runtime.resolve()) for module in modules):
        raise RuntimeError("Different RotomAI offline runtime already imported")
    return modules


def load_policy(source, runtime, parser_runtime, arm):
    encoder, choices, model_module, preview = components(source, runtime, parser_runtime)
    checkpoint = load_weight_data(source, arm)
    if (encoder.OBS_DIM_DOUBLES, encoder.OBS_VERSION_DOUBLES) != (888, checkpoint["obs_version"]):
        raise ValueError("RotomAI's encoder and vocabulary do not match the official actor")
    model = model_module.EntityTransformer(888, n_actions=214, n_bins=51, **checkpoint["arch"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), encoder.embed_doubles_battle, choices._canonical_slot_moves, preview.choose_preview


def project(logits, actions, team, moves):
    scores = logits.tolist()

    def encode(command, slot):
        if command["type"] == "pass":
            return 0
        if command["type"] == "switch":
            return 1 + team.index(ident(command["species"]))
        index, target = moves[slot].index(command["move_id"]), command["target"]
        if index >= 4 or not -2 <= target <= 2:
            raise ValueError("A course action is outside the RotomAI base codec")
        return 7 + 5 * index + target + 2

    def preference(action):
        left, right = (encode(action[name], slot) for slot, name in enumerate(SLOTS))
        return scores[0][left], -left, scores[1][right], -right

    return max(actions, key=preference)


class RotomCourse:
    needs_proxy_evidence = True
    needs_own_proposals = True
    needs_preview_request = True

    def __init__(self, policy, parser_source, parser_runtime, profiles):
        self.model, self.embed, self.moves, self.preview = policy
        self.observation = Observation(parser_source, parser_runtime)
        self.profiles = profiles
        self.metrics = Counter()

    def __call__(self, decision):
        if decision.phase != DRAFT:
            raise ValueError("RotomAI requires the active seat's request after Draft")
        self.metrics[DRAFT] += 1
        return tactical(decision, card_profiles=self.profiles)

    @torch.inference_mode()
    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase == DRAFT:
            return self(decision)
        packet = evidence["own_proxy"]["pivot"] | {"protocol_log": evidence["protocol_log"]}
        # Keep opponent representation as in native RotomAI, with preview
        # species followed by public reveals from the battle.
        self.observation.update(seat, packet, {})
        battle = self.observation.battle
        team = [self.observation.own_species[key] for key in battle.team]
        if decision.phase == PREVIEW:
            order = [team[int(index) - 1] for index in self.preview(battle).split()[-1]]
            self.metrics[PREVIEW] += 1
            return next(action for action in decision.actions if list(map(ident, action["leads"])) == order[:2]
                        and set(map(ident, action["bring"])) == set(order))
        if decision.phase != BATTLE:
            raise ValueError("Unrecognized RotomAI decision phase")
        tokens = torch.from_numpy(self.embed(battle)).unsqueeze(0)
        logits, _ = self.model(tokens)
        moves = [[move.id for move in self.moves(battle, index)] for index in range(2)]
        for index, name in enumerate(SLOTS):
            ids = {action[name]["move_id"] for action in decision.actions if action[name]["type"] == "move"}
            if len(ids) == 1 and not ids.issubset(moves[index]):
                moves[index] = list(ids)
        action = project(logits.reshape(2, SLOT_ACTIONS), decision.actions, team, moves)
        self.metrics["network_calls"] += 1
        return action


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--runtime", type=Path, required=True)
    args = cli.parse_args()
    install(args.source, args.runtime)
    print(f"Installed {len(runtime_fingerprints(args.source, args.runtime))} reviewed offline files")
