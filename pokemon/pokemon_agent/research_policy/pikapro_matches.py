"""Evaluate the native-learned course policy against Joint in stock Showdown."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import torch

from ..blind85 import used_pools
from ..battle_value import opponent as teacher_policy
from ..draft_last_pick import mean_ci
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import DRAFT, PREVIEW, ident
from ..joint import JointPolicy
from ..planning_preview import resolve_species
from ..sim import FORMAT, SEATS, Showdown, fingerprint, play_game
from ..strength import exact_lower
from ..tactics import load_card_profiles
from .pikapro_entities import ENTITY_MODELS, entity_model
from .pikapro_parity import WHEEL, choice_text
from .pikapro_selfplay import PolicyValue, catalog_ids, public_ids


def export_team(cards):
    stats = {"hp": "HP", "atk": "Atk", "def": "Def", "spa": "SpA", "spd": "SpD", "spe": "Spe"}
    rows = []
    for card in cards:
        lines = [card["species"] + (f" @ {card['item']}" if card.get("item") else ""),
                 f"Ability: {card['ability']}", f"Level: {card.get('level', 50)}", f"{card['nature']} Nature"]
        for key, label in (("evs", "EVs"), ("ivs", "IVs")):
            if values := card.get(key):
                lines.append(f"{label}: " + " / ".join(f"{number} {stats[stat]}" for stat, number in values.items()))
        lines.extend(f"- {move}" for move in card["moves"])
        rows.append("\n".join(lines))
    return "\n\n".join(rows)


def choice_key(text):
    if text.startswith("team "):
        picked = tuple(map(int, re.findall(r"\d", text[5:])))
        return (picked[:2], frozenset(picked[2:]))
    return tuple(tuple(int(token) if token.lstrip("+-").isdecimal() else token
                       for token in slot.split()) for slot in text.split(","))


def action_vocabulary(cards):
    names = {"move:recharge", "move:struggle"}
    for card in cards:
        names.add("species:" + ident(card["species"]))
        names.update("move:" + ident(move) for move in card["moves"])
    return {name: i for i, name in enumerate(sorted(names), 1)}


def action_features(vocabulary, decision, request):
    board = decision.observation
    actors = ([*board["active"], *board["opponents"]] if decision.phase != PREVIEW else [None] * 4)
    result = [vocabulary.get("species:" + mon["species"], 0) if mon else 0 for mon in actors]
    slots = request.get("active", [])
    for i in range(2):
        moves = (slots[i] or {}).get("moves", []) if i < len(slots) else []
        result.extend(vocabulary.get("move:" + moves[j]["id"], 0) if j < len(moves) else 0 for j in range(4))
    return np.asarray(result, dtype=np.float32)


class VisibleChannel:
    def __init__(self, rl, cards):
        self.rl, self.cards = rl, cards
        self.session = None
        self.offset = 0

    def receive(self, decision, seat, evidence):
        if decision.phase == PREVIEW:
            own = [self.cards[ident(mon["species"])] for mon in decision.observation["team"]]
            self.session = self.rl.ChannelSession(FORMAT, masks="joint", username=seat, hp="percent", team=export_team(own))
        lines = evidence["protocol_log"]
        if len(lines) < self.offset:
            raise RuntimeError("The public protocol rewound within one match")
        self.session.feed_many(lines[self.offset:])
        self.offset = len(lines)
        request = evidence["own_proxy"]["pivot"]["request"]
        self.session.feed("|request|" + json.dumps(request, separators=(",", ":")))
        return request


class LearnedCourse:
    needs_proxy_evidence = True
    needs_own_proposals = True
    needs_preview_request = True

    def __init__(self, rl, model, allowed, cards, profiles, device, mode, typing="legacy"):
        self.model, self.allowed, self.device = model, allowed, device
        self.local = JointPolicy(profiles)
        self.channel = VisibleChannel(rl, cards)
        self.metrics = Counter()
        self.mode = mode
        self.card_ids = catalog_ids(cards.values()) if mode != "legacy" else None
        self.roster = None
        self.vocabulary = action_vocabulary(cards.values()) if typing == "visible" else None

    def __call__(self, decision):
        if decision.phase != DRAFT:
            raise RuntimeError("A deployed model requires the visible Showdown player channel")
        return self.local(decision)

    @torch.inference_mode()
    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase == DRAFT:
            return self(decision)
        before = perf_counter()
        if decision.phase == PREVIEW:
            self.local.observe(decision)
            if self.card_ids is not None:
                own, foe = ([resolve_species(mon["species"], self.card_ids) for mon in decision.observation[key]]
                            for key in ("team", "opponent_team"))
                self.roster = np.asarray(public_ids(self.card_ids, own, foe, self.mode), dtype=np.float32)
        request = self.channel.receive(decision, seat, evidence)
        session = self.channel.session
        action = None
        if session.needs_action:
            legal = session.mask[self.allowed]
            if legal.any():
                raw = session.obs
                if self.roster is not None:
                    raw = np.concatenate((raw, self.roster))
                if self.model.action_context is not None:
                    features = (action_features(self.vocabulary, decision, request) if self.vocabulary is not None
                                else np.zeros(12, dtype=np.float32))
                    raw = np.concatenate((raw, features))
                obs = torch.as_tensor(raw, device=self.device)
                logits, _ = self.model(obs)
                index = logits.masked_fill(~torch.as_tensor(legal, device=self.device), -torch.inf).argmax().item()
                chosen = choice_key(session.choice([int(self.allowed[index])]))
                action = next((option for option in decision.actions if choice_key(choice_text(request, option)) == chosen), None)
                if action is None and decision.phase != PREVIEW:
                    # Some forced target choices omit the target in the protocol.
                    possible = [option for option in decision.actions if agrees(chosen, choice_key(choice_text(request, option)))]
                    if len(possible) == 1:
                        action = possible[0]
            self.metrics[f"{decision.phase}_model_us"] += round((perf_counter() - before) * 1e6)
        self.metrics[f"{decision.phase}_{'projected' if action is not None else 'fallback'}"] += 1
        if action is None:
            return self.local(decision)
        if decision.phase != PREVIEW:
            self.local.observe(decision)
            self.local.record(decision, action)
        return action


def agrees(chosen, expected):
    return len(chosen) == len(expected) and all(
        a == b or len(a) == 2 and a[0] == "move" and a == b[:2]
        for a, b in zip(chosen, expected, strict=True)
    )


def load(args, checkpoints, cards):
    wheel = args.source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl"
    if sha256(wheel.read_bytes()).hexdigest() != WHEEL:
        raise ValueError("Expected the attested 0.2.0 Windows wheel")
    sys.path.insert(0, str(args.runtime.resolve(strict=True)))
    from pikapro import __version__, rl

    if __version__ != "0.2.0":
        raise ValueError("Expected engine version 0.2.0")
    models = []
    for path in checkpoints:
        config = read(path.parent / "config.json")
        mode = config.get("rosters", "legacy")
        typing = config.get("typing", "legacy")
        if mode != "legacy" and fingerprint(catalog_ids(cards)) != config.get("catalog_ids_sha256"):
            raise ValueError("The published roster vocabulary differs from the training checkpoint")
        if typing != "legacy" and fingerprint(action_vocabulary(cards)) != config.get("action_vocabulary_sha256"):
            raise ValueError("The tactical vocabulary differs from the training checkpoint")
        if config.get("architecture") in ENTITY_MODELS:
            model = entity_model(config["architecture"])(**config["network"])
        else:
            model = PolicyValue(**config["network"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        models.append((model.to(args.device).eval(), np.asarray(config["action_indices"]), mode, typing))
    return rl, models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pools", type=int, required=True)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--opponent", choices=("joint", "forecast-replies"), default="joint")
    args = parser.parse_args()
    if args.output.exists() or args.pools < 1 or len({path.parent.name for path in args.checkpoint}) != len(args.checkpoint):
        parser.error("Use a new output directory, positive pools and distinct checkpoint directories")
    cards = read(CATALOG)
    roots = range(args.seed, args.seed + args.pools)
    pools = pools_for(cards, roots)
    if len(set(pools.values())) != args.pools or any(
        not used_pools(cards, workspace).isdisjoint(pools.values()) for workspace in (Path("."), *args.prior_workspace)
    ):
        raise ValueError("Use distinct development pools")
    source_paths = [Path(__file__), Path(__file__).with_name("pikapro_parity.py"),
                    Path(__file__).with_name("pikapro_selfplay.py"), Path("pokemon_agent/showdown.cjs"),
                    Path("package-lock.json"), *args.checkpoint,
                    *(path.parent / "config.json" for path in args.checkpoint)]
    if any(read(path.parent / "config.json").get("architecture") in ENTITY_MODELS for path in args.checkpoint):
        source_paths.append(Path(__file__).with_name("pikapro_entities.py"))

    def lock():
        return {str(path): sha256(path.read_bytes()).hexdigest() for path in source_paths}

    locked = lock()
    save(args.output / "registration.json", {"pools": pools, "sources": locked, "wheel_sha256": WHEEL,
         "stage": "complete development matches", "opponent": args.opponent, "api_attempts": 0, "device": args.device})
    torch.set_num_threads(1)
    rl, models = load(args, args.checkpoint, cards)
    profiles = load_card_profiles(cards, with_sets=True)
    indexed = {ident(card["species"]): card for card in cards}
    records = {path.parent.name: [] for path in args.checkpoint}
    began = perf_counter()
    with Showdown() as engine:
        for root in roots:
            for path, (model, allowed, mode, typing) in zip(args.checkpoint, models, strict=True):
                games = []
                for seat in SEATS:
                    policy = LearnedCourse(rl, model, allowed, indexed, profiles, args.device, mode, typing)
                    policies = {player: policy if player == seat else teacher_policy(profiles, args.opponent) for player in SEATS}
                    samples = defaultdict(list)
                    winner = play_game(engine, cards, policies, root, samples)
                    games.append({"actor": seat, "winner": winner, "clocks": dict(samples),
                                  "model": dict(policy.metrics)})
                records[path.parent.name].append(games)
                save(args.output / "batches" / f"{root}-{path.parent.name}.json", games)
    if locked != lock():
        raise RuntimeError("Locked model or source input changed during the benchmark")
    report = {}
    for name, matches in records.items():
        pair_wins = [sum(game["actor"] == game["winner"] for game in pair) for pair in matches]
        metrics = Counter()
        events = Counter()
        times = defaultdict(list)
        for pair in matches:
            for game in pair:
                metrics.update(game["model"])
                events.update(event for values in game["clocks"].values() for _, _, event in values if event)
                for phase, elapsed, _ in game["clocks"][game["actor"]]:
                    times[phase].append(elapsed)
        count = len(pair_wins)
        report[name] = {"wins": sum(pair_wins), "games": 2 * count,
                        "win_rate_95": mean_ci([wins / 2 for wins in pair_wins]),
                        "conservative_cluster_95": [exact_lower(pair_wins.count(2), count, .025),
                            1 - exact_lower(pair_wins.count(0), count, .025)],
                        "clock_p95_ms": {phase: float(np.quantile(values, .95)) for phase, values in times.items()},
                        "model": dict(metrics), "clock_events": dict(events)}
        print(name, report[name], flush=True)
    save(args.output / "report.json", {"report": report, "pools": pools, "opponent": args.opponent,
         "records": records, "wall_seconds": perf_counter() - began})


if __name__ == "__main__":
    main()
