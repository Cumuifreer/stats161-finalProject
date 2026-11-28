"""Run AlphaMon's reviewed offline search with a reconstructed release-era vocabulary."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
from io import StringIO
import itertools
import math
from pathlib import Path
import re
from time import perf_counter
from typing import Dict, List, Optional, Tuple
from zipfile import ZipFile

import numpy as np
from numpy.core.multiarray import scalar
import torch

from ..battle_league import configure_torch
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, DRAFT, PREVIEW, ident
from ..joint import JointPolicy
from ..sim import SEATS, Showdown, fingerprint, play_game
from ..tactics import SLOTS, load_card_profiles
from .search_selfplay import reserved_pools
from .terminal_gate_audit import digest


REVISION = "df25d619417ee1f56f0b6d751b873f11d130c3a5"
WEIGHTS = "efcdcdf54bbc881a395980822d969e460047690ef65033ad9ea3e91839a6ec7d"
ARCHIVE = "d27cf42078ff04b19096b44682965d9eb889c314f97435ab9ffbe4f47d2d8932"
PARTS = {
    "src/data/vocab_manager.py": "ee41d96544cce5301c4115ed9233a2e0f5b33f64f80874594592399627ba276d",
    "src/data/parser.py": "c35d82821dedcce8013246297ab2ca8d36365ca7a0ab73a3935a37aeca2c06f6",
    "src/model/transformer.py": "d853dcd4afb21af52314617729ba899351a24a1e12e2c28986b4685c9338b8b9",
    "src/monte_carlo_search.py": "4227ae8b376ef8a0e56e7e25d033f1d220605616187c20a29643d16e434dbe4b",
}
DEX_FILES = {"MON": "historical-pokedex-before-flox.ts", "MOVE": "historical-moves.ts", "ABIL": "historical-abilities.ts",
             "ITEM": "historical-items.ts", "TYPE": "historical-typechart.ts"}
ENTRY = re.compile(r'^\t(?P<id>"[^"\\]*(?:\\.[^"\\]*)*"|[\w$]+):\s*\{', re.M)
NAME = re.compile(r'''^\t\tname:\s*("[^"\\]*(?:\\.[^"\\]*)*"|'[^'\\]*(?:\\.[^'\\]*)*')''', re.M)
TYPES = re.compile(r'^\t\ttypes:\s*(\[[^\n]*\])', re.M)


def artifact_lock(root):
    paths = ("release-era-source.zip", "alphamon_finetuned__best.pt", *DEX_FILES.values())
    return {name: digest(root / name) for name in paths}


def read_nodes(root, member):
    with ZipFile(root / "release-era-source.zip") as archive:
        raw = archive.read(f"alphamon-{REVISION}/{member}")
    if sha256(raw).hexdigest() != PARTS[member]:
        raise ValueError(f"Changed reviewed AlphaMon module {member}")
    return ast.parse(raw).body


def desk_records(path, species):
    source = path.read_text(encoding="utf-8-sig")
    entries = list(ENTRY.finditer(source))
    if not entries:
        raise ValueError(f"No historical Showdown records at {path}")
    entities = {}
    for entry, end in zip(entries, [*entries[1:], None], strict=True):
        key = entry["id"].strip('"')
        fields = source[entry.end():end.start() if end else len(source)]
        if path.name.endswith("typechart.ts"):
            entities[key] = {"name": key}
        else:
            match = NAME.search(fields)
            if match is None:
                raise ValueError(f"No name for {key} at {path}")
            record = {"name": ast.literal_eval(match[1])}
            if species and (types := TYPES.search(fields)):
                record["types"] = ast.literal_eval(types[1])
            entities[key] = record
    return entities


class OfflineVocabulary:
    def __init__(self, root):
        definition = next(node for node in read_nodes(root, "src/data/vocab_manager.py") if isinstance(node, ast.ClassDef))
        constants = {node.targets[0].id: node.value.value for node in definition.body if isinstance(node, ast.Assign)
                     and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)}
        for name, value in constants.items():
            setattr(self, name, value)
        init = next(node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        special = next(node.value for node in init.body if isinstance(node, ast.Assign) and node.targets[0].attr == "special_tokens")
        tokens = {constants[node.attr] for node in special.elts}
        self.pokedex = None
        vocab = {"STATUS": "brn par slp frz psn tox".split(), "MECH": "drain recoil confusion trap lockedmove struggle".split(),
                 "STAT": "atk def spa spd spe accuracy evasion".split(), "WEATHER": ["none"], "KW": ["spread", "notarget"],
                 "HP": list(map(str, range(101))), "SWAP": list(map(str, range(1, 7)))}
        for category, file in DEX_FILES.items():
            records = desk_records(root / file, category == "MON")
            vocab[category] = [record["name"] for record in records.values()]
            if category == "MON":
                self.pokedex = records
        tokens.update(self.formatted_token(group, name) for group, names in vocab.items() for name in names)
        self.reverse = sorted(tokens)
        self.vocab = {token: i for i, token in enumerate(self.reverse)}

    def load_vocab(self):
        return self.vocab

    def get_pokedex(self):
        return self.pokedex

    def __len__(self):
        return len(self.reverse)

    def tokenize(self, token):
        return self.vocab.get(token, self.vocab[self.UNK_TOKEN])

    def decode(self, token):
        return self.reverse[token]

    @staticmethod
    def formatted_token(category, name):
        return f"{category}:{name.upper().replace(' ', '_').replace('-', '_')}"


def reviewed_definitions(root, member, namespace):
    # Execute only the pinned reviewed definitions. The loader omits the
    # upstream import and path setup code and never loads the web clients.
    declarations = [node for node in read_nodes(root, member) if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    exec(compile(ast.Module(body=declarations, type_ignores=[]), member, "exec"), namespace)
    return namespace


class AlphaMonRuntime:
    def __init__(self, root, device):
        locked = artifact_lock(root)
        if locked["release-era-source.zip"] != ARCHIVE or locked["alphamon_finetuned__best.pt"] != WEIGHTS:
            raise ValueError("The source archive or AlphaMon weights do not match the reviewed release")
        self.lock = locked
        self.vm = OfflineVocabulary(root)
        enums = {"torch": torch, "np": np, "itertools": itertools, "math": math, "List": List, "Dict": Dict,
                 "Optional": Optional, "Tuple": Tuple, "VocabManager": OfflineVocabulary}
        transformer = reviewed_definitions(root, "src/model/transformer.py",
                                           enums | {"nn": torch.nn, "F": torch.nn.functional})["AlphaMonGPT"]
        tokenizer = reviewed_definitions(root, "src/data/parser.py",
            enums | {"re": re, "open": lambda log, *_args: StringIO(log)})["LogTokenizer"]
        self.tokenizer = tokenizer(self.vm)
        weight = root / "alphamon_finetuned__best.pt"
        numpy_types = [(scalar, "numpy._core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]
        with torch.serialization.safe_globals(numpy_types):
            state = torch.load(weight, weights_only=True, mmap=True, map_location="cpu")["model_state_dict"]
        state = {name.removeprefix("_orig_mod."): value for name, value in state.items()}
        size, width = state["token_embedding.weight"].shape
        if len(self.vm) != size:
            raise ValueError(f"Vocabulary has {len(self.vm)} tokens, checkpoint requires {size}")
        context = state["position_embedding.weight"].shape[0]
        model = transformer(vocab_size=size, d_model=width, n_head=8, n_layers=6, max_len=context)
        model.load_state_dict(state)
        self.device, self.context = torch.device(device), context
        search = reviewed_definitions(root, "src/monte_carlo_search.py", enums | {"AlphaMonGPT": transformer,
            "TURN": "turn", "TEAM_PREVIEW": "teampreview", "FAINT": "faint"})
        self.search = search["MonteCarloSearcher"](model, self.vm, device=str(self.device))
        self.by_id = {(token.split(":", 1)[0], ident(token.split(":", 1)[1])): i for i, token in enumerate(self.vm.reverse)
                      if token.startswith(("MON:", "MOVE:", "ITEM:"))}
        self.vocab_sha256 = sha256("\n".join(self.vm.reverse).encode("utf-8")).hexdigest()

    def bias(self, packet):
        data = torch.zeros((1, len(self.vm)), device=self.device)
        for mon in packet["request"]["side"]["pokemon"]:
            species = mon["details"].split(",", 1)[0]
            for category, names in (("MON", [species]), ("MOVE", mon.get("moves", ())), ("ITEM", [mon.get("item", "")])):
                for name in names:
                    if (index := self.by_id.get((category, ident(name)))) is not None:
                        data[0, index] += 2.
        return data

    def choose(self, log, seat, objective, packet, rollouts, tokens):
        sequence = self.tokenizer.tokenize_replay("\n".join(log))
        if sequence and sequence[-1] == self.vm.tokenize(self.vm.EOS_TOKEN):
            sequence.pop()
        unknown = sum(token == self.vm.tokenize(self.vm.UNK_TOKEN) for token in sequence)
        sequence = sequence[-(self.context - tokens - 8):]
        cuda = [self.device.index or 0] if self.device.type == "cuda" else []
        seed = int(fingerprint(["alphamon-course-v1", seat, log])[:12], 16)
        with torch.random.fork_rng(devices=cuda):
            torch.manual_seed(seed)
            results = self.search.search_move(sequence, num_rollouts=rollouts, rollout_len=tokens, temperature=.7,
                as_player=SEATS.index(seat) + 1, objective=objective, logit_bias=self.bias(packet) if objective == "turn" else None)
        return results, unknown


def matches_slot(legal, native, player):
    if native.get("tera") or legal["type"] != native["type"]:
        return False
    if native["type"] == "switch":
        return ident(legal.get("species", "")) == ident(native["mon"].removeprefix("MON:"))
    if legal["move_id"] != ident(native["move"].removeprefix("MOVE:")):
        return False
    side, target_player = native.get("target_side"), native.get("target_player")
    if not side or not target_player:
        return True
    target = (1 if side == "[SIDE_A]" else 2) * (-1 if target_player == player else 1)
    return legal["target"] in (0, target)


class AlphaMonCourse:
    needs_proxy_evidence = True
    needs_own_proposals = True
    needs_preview_request = True

    def __init__(self, runtime, profiles, rollouts, tokens):
        self.runtime = runtime
        self.local = JointPolicy(profiles)
        self.rollouts, self.tokens = rollouts, tokens
        self.metrics = Counter()

    def __call__(self, decision):
        return self.local(decision)

    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase == DRAFT:
            return self.local(decision)
        self.local.observe(decision)
        if len(decision.actions) == 1:
            choice = decision.actions[0]
            self.local.record(decision, choice)
            self.metrics["single_legal"] += 1
            return choice
        packet = evidence["own_proxy"]["pivot"]
        replacement = bool(evidence.get("force_switch"))
        objective = "teampreview" if decision.phase == PREVIEW else "faint" if replacement else "turn"
        ranked = decision.actions
        if decision.phase == BATTLE:
            preferred = [action for action, _ in self.local.rank(decision)]
            ranked = [*preferred, *(action for action in decision.actions if action not in preferred)]
        start = perf_counter()
        returned, unknown = self.runtime.choose(evidence["protocol_log"], seat, objective, packet, self.rollouts, self.tokens)
        self.metrics[f"{objective}_model_calls"] += 1
        self.metrics[f"{objective}_model_us"] += round((perf_counter() - start) * 1e6)
        self.metrics["unknown_protocol_tokens"] += unknown
        choice, source = self.project(returned, ranked, objective, seat)
        self.metrics[source] += 1
        if choice is None:
            return self.local(decision)
        if decision.phase == BATTLE:
            self.local.record(decision, choice)
        return choice

    @staticmethod
    def project(suggestions, menu, objective, seat):
        player = "[P1]" if seat == "p1" else "[P2]"
        partial = None
        for row in suggestions:
            if objective == "teampreview":
                leads, sep, bench = row["action"].partition(" | Back: ")
                if not sep:
                    continue
                front = {ident(x) for x in leads.removeprefix("Leads: ").split(", ")}
                chosen = front | {ident(x) for x in bench.split(", ")}
                if candidate := next((a for a in menu if set(map(ident, a["leads"])) == front
                                      and set(map(ident, a["bring"])) == chosen), None):
                    return candidate, "native_preview"
                continue
            slots = row["slot_actions"]
            expected = {slot: slots[name] for slot, name in zip(SLOTS, ("[SIDE_A]", "[SIDE_B]"), strict=True) if name in slots}
            if not expected:
                continue
            if objective == "faint":
                native = next(iter(expected.values()))
                if candidate := next((a for a in menu if any(matches_slot(a[s], native, player) for s in SLOTS)), None):
                    return candidate, "native_replacement"
                continue
            for candidate in menu:
                if all(matches_slot(candidate[slot], native, player) for slot, native in expected.items()):
                    if all(slot in expected or candidate[slot]["type"] == "pass" for slot in SLOTS):
                        return candidate, "native_joint"
                    if partial is None:
                        partial = candidate
                    break
        return (partial, "native_partial") if partial is not None else (None, "local_fallback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rollouts", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pools", type=int, required=True)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists() or args.pools < 1 or not 8 <= args.rollouts <= 128 or not 16 <= args.tokens <= 128:
        parser.error("Use fresh output, positive pools and bounded rollout settings")
    configure_torch()
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pools))
    pools = pools_for(cards, roots)
    if not reserved_pools(cards, args.prior_workspace, ()).isdisjoint(pools.values()):
        raise ValueError("AlphaMon calibration needs unused card pools")
    runtime = AlphaMonRuntime(args.fixture, args.device)
    profiles = load_card_profiles(cards, with_sets=True)
    lock = {"pools": pools, "catalog": fingerprint(cards), "source": digest(Path(__file__)), "files": runtime.lock,
            "vocab_sha256": runtime.vocab_sha256, "vocab_rows": len(runtime.vm), "vocab_provenance": "inferred before CAP Flox",
            "rollouts": args.rollouts, "tokens": args.tokens, "device": args.device, "blind": False}
    save(args.output / "registration.json", lock)
    elapsed = perf_counter()
    records, telemetry = {}, Counter()
    with Showdown() as engine:
        for root in roots:
            games = records[str(root)] = []
            for seat in SEATS:
                alpha = AlphaMonCourse(runtime, profiles, args.rollouts, args.tokens)
                policies = {player: alpha if player == seat else JointPolicy(profiles) for player in SEATS}
                samples = defaultdict(list)
                winner = play_game(engine, cards, policies, root, samples)
                games.append({"actor": seat, "winner": winner, "metrics": dict(alpha.metrics), "clocks": dict(samples)})
                telemetry.update(alpha.metrics)
            save(args.output / "batches" / f"{root}.json", games)
            print(root, [g["winner"] == g["actor"] for g in games], flush=True)
    if artifact_lock(args.fixture) != runtime.lock or digest(Path(__file__)) != lock["source"]:
        raise RuntimeError("AlphaMon calibration inputs changed")
    save(args.output / "matches.json", {"pools": pools, "records": records, "usage": dict(telemetry),
        "wins": sum(g["winner"] == g["actor"] for games in records.values() for g in games),
        "games": 2 * len(roots), "seconds": perf_counter() - elapsed})


if __name__ == "__main__":
    main()
