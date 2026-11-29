"""Run Nidozo's reviewed doubles adviser on the course's legal joint menu."""

from collections import Counter
from functools import cache
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys

from ..game import BATTLE, ident
from ..joint import JointPolicy
from ..tactics import SLOTS
from .vgc_bench_observation import Observation, offline_parser, parser_fingerprints


NAME = "nidozo-native-adviser-course"
COMMIT = "37db7dbf36e223a4352743a9d40ac6b0d2a135a0"
PACKAGE = "_course_nidozo"
SOURCE = Path("src/nidozo/battle/heuristics")
MODULES = {
    "context.py": "35054a8a081da039dc1971feff727575fd50b23f3ea517147de007c42c499498",
    "damage.py": "5ec169840b3c80062535690bcc1f1c0ec1e0be08b9df0689a06364778976f84f",
    "doubles.py": "625a63263fb4a5391446ab775ed1746666253548861f2122b4696a44a5183b11",
    "hazards.py": "af6bdf5b18b1463e48617d76c1f8ebbb537a788c05791fd474078dfdc31d16d7",
    "moves.py": "59875df4d11f7d835947c1e3f47c3bc2ca8af767bb7aeaf2f0483113b4df5f06",
    "status.py": "269878c6fbb922b46238fd0eb6962809196406c237490369744f6fbb8a696f56",
    "switching.py": "4b59300cd8c766db2fea15353dda009563feb52def05dde820c53501fb0705b7",
    "type_chart.py": "876b3dbb18f11ae67e6ba0aaa1452cd1aecb1e7b414df5265ebb6ca0fd3fc31d",
}
LICENSE = "18ca6b55edd993bffb9b08f302ae4c6295a42355c57e9d35685d097be0fc27c3"


def reviewed_assets(path):
    assets = {}
    for name, expected in MODULES.items():
        text = (path / SOURCE / name).read_bytes()
        if sha256(text).hexdigest() != expected:
            raise ValueError(f"Nidozo source differs from the reviewed file: {name}")
        assets[f"battle/heuristics/{name}"] = text.replace(b"poke_env.", b"_vgc_poke_env.").replace(
            b"from nidozo.", f"from {PACKAGE}.".encode())
    license_text = (path / "LICENSE").read_bytes()
    if sha256(license_text).hexdigest() != LICENSE:
        raise ValueError("The reviewed Nidozo license changed")
    assets.update({name: b"" for name in ("__init__.py", "battle/__init__.py", "battle/heuristics/__init__.py")})
    return assets | {"LICENSE": license_text}


def install(source, runtime):
    if runtime.exists():
        raise ValueError("Use a fresh isolated Nidozo runtime")
    for name, content in reviewed_assets(source).items():
        path = runtime / PACKAGE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)


def source_lock(source, runtime, parser_source, parser_runtime):
    expected = {name: sha256(blob).hexdigest() for name, blob in reviewed_assets(source).items()}
    package = runtime / PACKAGE
    actual = {path.relative_to(package).as_posix(): sha256(path.read_bytes()).hexdigest()
              for path in package.rglob("*") if path.is_file() and "__pycache__" not in path.parts}
    if expected != actual:
        raise ValueError("The isolated Nidozo runtime differs from the reviewed dependency slice")
    return {"commit": COMMIT, "lineage": "Nidozo", "license": "MIT", "files": actual,
            "parser": parser_fingerprints(parser_source, parser_runtime),
            "adapter_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "draft": "course Joint", "preview": "course Joint",
            "battle": "published Nidozo heuristic adviser with deterministic course action selection", "api_attempts": 0}


@cache
def adviser(runtime, parser_runtime):
    offline_parser(parser_runtime)
    sys.path.insert(0, str(runtime.resolve()))
    try:
        mod = import_module(f"{PACKAGE}.battle.heuristics.doubles")
    finally:
        sys.path.pop(0)
    if Path(mod.__file__).resolve().parents[2] != (runtime / PACKAGE).resolve():
        raise ValueError("A different Nidozo runtime is loaded in this process")
    return mod


def pct(value):
    return float(value.strip("~%")) / 100 if value else 0.


def scores(mod, battle, decision):
    advisory = mod.score_doubles_actions(battle)
    foes = battle.opponent_active_pokemon
    weather = advisory["battle_context"]["weather"]
    table = []
    for i, slot in enumerate(SLOTS):
        current = battle.active_pokemon[i] if i < len(battle.active_pokemon) else None
        available = battle.available_moves[i] if i < len(battle.available_moves) else []
        moves = {move.id: move for move in available}
        switches = {ident(row["species"]): row["switch_quality"] for row in advisory[slot]["switch_scores"]}
        recorded = {row["move_id"]: row for row in advisory[slot]["move_scores"]}
        outcomes = {}
        for action in decision.actions:
            order = action[slot]
            key = (order["type"], order.get("move_id", order.get("species")), order.get("target"))
            if key in outcomes:
                continue
            if order["type"] == "pass":
                outcomes[key] = 0.
            elif order["type"] == "switch":
                quality = switches.get(ident(order["species"]))
                outcomes[key] = -.1 + .18 * quality if quality is not None else None
            else:
                move = moves.get(order["move_id"])
                row = recorded.get(order["move_id"])
                if move is None or row is None:
                    outcomes[key] = None
                    continue
                target = order.get("target", 0)
                if row["is_status"]:
                    outcomes[key] = .15 if row["notes"] else .07
                    continue
                if target < 0:
                    outcomes[key] = -.5
                    continue
                targets = [foes[target - 1]] if 0 < target <= len(foes) else foes if not target else []
                impacts = []
                for foe in targets:
                    if foe is None or foe.fainted:
                        continue
                    exact = mod._score_move(move, current, foe, battle, weather)
                    damage = pct(exact["accuracy_adjusted_pct"])
                    impacts.append(min(foe.current_hp_fraction, damage) + .35 * (damage >= foe.current_hp_fraction))
                spread = row["targeting"] in ("spread_foes", "hits_ally_too")
                penalty = .30 if row["targeting"] == "hits_ally_too" and any("ALLY HIT" in note for note in row["notes"]) else 0.
                outcomes[key] = (sum(impacts) * .75 if spread and len(impacts) > 1 else max(impacts, default=0.)) - penalty
        table.append(outcomes)
    return table


class NidozoCourse:
    needs_proxy_evidence = True
    needs_own_proposals = True

    def __init__(self, mod, parser_source, parser_runtime, profiles):
        self.mod = mod
        self.parser = Observation(parser_source, parser_runtime)
        self.base = JointPolicy(profiles)
        self.metrics = Counter()

    def __call__(self, decision):
        self.metrics[decision.phase] += 1
        return self.base(decision)

    def choose_with_public_history(self, decision, seat, evidence):
        if decision.phase != BATTLE:
            return self(decision)
        self.metrics[BATTLE] += 1
        packet = evidence["own_proxy"]["pivot"] | {"protocol_log": evidence["protocol_log"]}
        self.parser.update(seat, packet, {})
        table = scores(self.mod, self.parser.battle, decision)
        options = []
        for action in decision.actions:
            values = [parts[(atom["type"], atom.get("move_id", atom.get("species")), atom.get("target"))]
                      for parts, atom in zip(table, (action[slot] for slot in SLOTS), strict=True)]
            if all(value is not None for value in values):
                options.append((sum(values), action))
        if not options:
            self.metrics["course_fallback"] += 1
            return self.base(decision)
        chosen = self.choose_ranked(decision, options)
        self.metrics["adviser_played"] += 1
        self.metrics["legal_joint_options"] += len(options)
        self.metrics["course_joint_options"] += len(decision.actions)
        self.base.observe(decision)
        self.base.record(decision, chosen)
        return chosen

    def choose_ranked(self, decision, options):
        return max(options, key=lambda pair: pair[0])[1]


class NidozoDeepSeekCourse(NidozoCourse):
    """Course adaptation of the Nidozo adviser with DeepSeek making legal choices."""

    def __init__(self, mod, parser_source, parser_runtime, profiles, service):
        super().__init__(mod, parser_source, parser_runtime, profiles)
        self.service = service

    def select(self, decision, ranked):
        from ..research_ai85.providers import select_deepseek

        first = ranked[0][1]
        if len(ranked) < 2:
            return first
        labels = {str(index): {"action": action, "adviser_score": score}
                  for index, (score, action) in enumerate(ranked)}
        seconds = min(8., (decision.seconds_left or 8.) - 1.)
        state = {"phase": decision.phase, "visible_state": decision.observation,
                 "move_details": decision.move_info, "legal_options": labels}
        count = len(self.service.records)
        response = select_deepseek(
            self.service, decision.phase, state,
            "Coordinate both slots as a VGC player. Use the adviser's damage and switch scores, "
            "but account for speed control, denial and the following turn. During draft build "
            'a coherent six and during preview pick four with viable leads and switch-ins. Return {"id":"0"}.',
            seconds,
        )
        chosen_id = response.get("id")
        accepted = isinstance(chosen_id, str) and chosen_id in labels
        action = decision.validate(labels[chosen_id]["action"]) if accepted else first
        if len(self.service.records) != count:
            self.service.records[-1].update(accepted=accepted, changed=action != first)
        self.metrics["deepseek_decisions"] += accepted
        self.metrics["deepseek_nondefault"] += action != first
        return action

    def __call__(self, decision):
        from ..game import DRAFT, PREVIEW
        from ..planning_preview import diverse_deployments
        from ..tactics import tactical_actions

        if decision.phase not in (DRAFT, PREVIEW):
            return super().__call__(decision)
        self.metrics[decision.phase] += 1
        ordered = list(tactical_actions(decision, card_profiles=self.base.profiles))
        if decision.phase == PREVIEW:
            ordered = diverse_deployments(ordered, ordered[0], 12)
        return self.select(decision, [(None, action) for action in ordered])

    def choose_ranked(self, decision, options):
        ranked = sorted(options, key=lambda pair: pair[0], reverse=True)
        return self.select(decision, ranked[:12])
