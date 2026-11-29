"""Compare Battle variants on a shared Draft and Preview per seat."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .. import lab85, quicksilver80
from ..blind85 import used_pools
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..game import BATTLE, DRAFT, PREVIEW, ident
from ..pivot import PivotOpponent
from ..planning_bench import Challenger, configure_worker, paired_gain
from ..research80.scouting.replies import ForecastReplies80
from ..sim import SEATS, fingerprint
from ..strength import summarize
from ..strength85 import FROZEN_PACKAGE
from . import champions_lab_opponent, opening_world_screen, reply_guard
from .abra_opponent import ABRA, AbraCourse, AbraEngine
from .champteams_opponent import ArenaEngine, load_observer
from .reply_guard_matches import BASE_EVALUATE, snapshot as guard_snapshot
from .terminal_gate_audit import digest


CROSS_ARM = "native-preview-cross"
SIX_WORLD_ARM = "native-preview-six-worlds"
FINALIST_RESERVE_ARM = "finalist-reserve"
MATRIX_ARMS = ("finalist-matrix-pooled", "finalist-matrix-conditioned")
TERMINAL_ARM = "finalist-terminal-probe"
PARALLEL_ARM = "finalist-parallel-precision"
PARALLEL_SHADOW = "finalist-parallel-shadow"
EFFECT_ARM = "finalist-action-effect"
PUBLIC_REPLY_ARM = "public-reply-calibrated"
PUBLIC_REPLY_SHADOW = "public-reply-shadow"


class OpeningReplay:
    """Replay only the player-facing setup decisions. Forward ordinary Battle."""

    def __init__(self, policy, picks, lineup, forecast=None, agreement=None):
        self.policy = policy
        self.picks = iter(picks)
        self.lineup = lineup
        self.forecast = forecast
        self.agreement = agreement

    def __getattr__(self, name):
        value = getattr(self.policy, name)
        return self._choose_with_public_history if name == "choose_with_public_history" else value

    def _choose_with_public_history(self, decision, seat, evidence):
        if decision.phase == BATTLE:
            return self.policy.choose_with_public_history(decision, seat, evidence)
        return self(decision)

    def __call__(self, decision):
        if decision.phase == DRAFT:
            return decision.validate({"type": "draft_pick", "card_id": next(self.picks)})
        if decision.phase != PREVIEW:
            return self.policy(decision)
        action = decision.validate(self.lineup)
        if isinstance(self.policy, Challenger):
            battle = self.policy.battle
            battle.observe_preview(decision, action)
            if self.forecast is not None:
                battle.opening_forecast = self.forecast
                if isinstance(battle, ForecastReplies80):
                    battle.observe_style(self.agreement)
        elif isinstance(self.policy, AbraCourse):
            self.policy.policy.observe(decision)
            self.policy.metrics[PREVIEW] += 1
        return action


@contextmanager
def position_value(battle, cards, model_path):
    model = read(model_path)
    if model["version"] != 3 or model["cards"] != fingerprint(cards):
        raise ValueError("The learned leaf requires a version 3 model for the course catalog")
    battle.worker.call("configure", cards=cards, position_model={
        name: model[name] for name in ("version", "scale", "pressure", "layers")
    })
    try:
        yield
    finally:
        configure_worker(battle.worker, cards, lab85.MODELS / "value-v2.json")


def evaluate(root, cards, rival, args, spec):
    original_play, original_opponent = lab85.play, lab85.opponent
    by_seat = {}
    native_review = None
    finalist_runtime = None
    finalist_models = {}
    public_reply = None
    preview_ablation = args.preview_reserves or args.native_preview

    def capture(experiment, catalog, seed, seat, enemy, foe, indexed, candidate):
        result = original_play(experiment, catalog, seed, seat, enemy, foe, indexed, candidate)
        preview = candidate.preview
        by_seat[seat] = (deepcopy(result["roster"]), deepcopy(result["lineups"]),
                         deepcopy(preview.opposition_forecast), deepcopy(getattr(preview.lead_prior, "agreement", None)),
                         result["clocks"][seat][PREVIEW][0])
        if args.native_preview:
            result["public_preview_forecast"] = deepcopy(preview.opposition_forecast)
        if isinstance(foe, champions_lab_opponent.ChampionsLabCourse):
            result["external_policy"] = dict(foe.metrics)
        return result

    def play(experiment, catalog, seed, seat, enemy, foe, indexed, candidate):
        nonlocal native_review, finalist_runtime, public_reply
        rosters, lineups, forecast, agreement, preview_ms = by_seat[seat]
        rival_seat = next(name for name in SEATS if name != seat)
        course = OpeningReplay(candidate, rosters[seat], lineups[seat], forecast, agreement)
        replay = OpeningReplay(foe, rosters[rival_seat], lineups[rival_seat])
        with ExitStack() as stack:
            model_course = None
            finalist_counts = None
            reply_counts = None
            review = cross_check = None
            if preview_ablation:
                if args.native_preview:
                    from .native_preview_search import NativePreviewReview

                    if native_review is None:
                        native_review = NativePreviewReview(args.source, args.runtime, indexed,
                                                            args.native_preview_device, args.native_preview_backend)
                    review = native_review
                    if intervention_arm == CROSS_ARM:
                        from .preview_cross_check import ShowdownConfirmation

                        cross_check = ShowdownConfirmation(candidate.preview.reviewer)
                else:
                    from .preview_reserves import ReserveReview

                    review = ReserveReview(candidate.preview.reviewer)
                extra = candidate.preview.lead_prior.extra_seconds

                class PreviewReplay(OpeningReplay):
                    def __call__(self, decision):
                        if decision.phase == PREVIEW:
                            deadline = perf_counter() + min(24. + extra, decision.seconds_left - 3.) - preview_ms / 1000
                            if args.native_preview:
                                self.lineup = review(decision, self.lineup, self.forecast, deadline,
                                                     cross_check=cross_check,
                                                     worlds=6 if intervention_arm == SIX_WORLD_ARM else 4)
                            else:
                                self.lineup = review(decision, self.lineup, self.forecast, deadline)
                        return super().__call__(decision)

                course = PreviewReplay(candidate, rosters[seat], lineups[seat], forecast, agreement)
            elif getattr(args, "finalist_parallel_precision", False):
                from .battle_finalists import attach
                from .battle_parallel_precision import EXTRA_SECONDS, TURN_LIMIT, ParallelPrecision, ParallelTerminal

                # Each game starts with its own warm-up and timeout state.
                worker_pool = stack.enter_context(ParallelPrecision(cards))
                terminal = ParallelTerminal(worker_pool, act=intervention_arm == PARALLEL_ARM)
                finalist_counts = Counter()
                stack.enter_context(attach(candidate.battle, None, None, None, terminal=terminal,
                                           counts=finalist_counts, terminal_extra=EXTRA_SECONDS,
                                           terminal_turns=range(1, TURN_LIMIT + 1)))
            elif getattr(args, "finalist_terminal_probe", False):
                from .battle_finalists import attach
                from .battle_finalist_probe import TerminalProbe

                terminal = TerminalProbe(probe_worker, act=intervention_arm == TERMINAL_ARM)
                finalist_counts = Counter()
                stack.enter_context(attach(candidate.battle, None, None, None,
                                           terminal=terminal, counts=finalist_counts))
            elif (getattr(args, "finalist_weights", None) or getattr(args, "finalist_matrix_heads", None)
                  or getattr(args, "finalist_effect", None)):
                import torch
                from .battle_finalists import attach
                from .pikapro_league import load_policy
                from .pikapro_portable import native
                from .pikapro_selfplay import shared_actions

                if finalist_runtime is None:
                    torch.set_num_threads(1)
                    package, rl, _ = native(args.source, args.runtime)
                    finalist_runtime = rl, shared_actions(package.ActionSpace("gen9vgc"))
                rl, allowed = finalist_runtime
                matrix_review, model = None, None
                if getattr(args, "finalist_effect", None):
                    from .battle_action_effect_review import EffectReview

                    if intervention_arm not in finalist_models:
                        finalist_models[intervention_arm] = EffectReview(
                            args.finalist_effect, allowed, act=intervention_arm == EFFECT_ARM)
                    matrix_review = finalist_models[intervention_arm]
                elif getattr(args, "finalist_matrix_heads", None):
                    from .battle_finalist_matrix_review import MatrixReview

                    if intervention_arm not in finalist_models:
                        shadow = intervention_arm == FINALIST_RESERVE_ARM
                        path = args.finalist_matrix_heads[1 if shadow else MATRIX_ARMS.index(intervention_arm)]
                        finalist_models[intervention_arm] = MatrixReview(path, cards, allowed, act=not shadow)
                    matrix_review = finalist_models[intervention_arm]
                elif intervention_arm == FINALIST_RESERVE_ARM:
                    model = False
                else:
                    if intervention_arm not in finalist_models:
                        path = args.finalist_weights[args.arms.index(intervention_arm) - 2]
                        loaded, config = load_policy(path, allowed, "cpu")
                        if (loaded.action_context is not None or config.get("rosters", "legacy") != "legacy"
                                or config.get("typing", "legacy") != "legacy"):
                            raise ValueError("A finalist model differs from the registered native observation")
                        loaded.eval()
                        with torch.inference_mode():
                            loaded(torch.zeros((1, config["network"]["inputs"])))
                        finalist_models[intervention_arm] = loaded
                    model = finalist_models[intervention_arm]
                finalist_counts = Counter()
                public = {ident(card["species"]): card for card in cards}
                stack.enter_context(attach(candidate.battle, rl, allowed, public, model=model,
                                           review=matrix_review, counts=finalist_counts))
            elif args.checkpoint:
                from .pikapro_search_study import load_runtime, install
                from .pikapro_matches import LearnedCourse

                rl, [(model, allowed, mode, typing)] = load_runtime(args.checkpoint, args.source, args.runtime, CATALOG)
                if mode != "legacy" or typing != args.proposal_typing:
                    raise ValueError("The proposal model does not match the registered public observation")
                by_species = {ident(card["species"]): card for card in cards}
                model_course = LearnedCourse(rl, model, allowed, by_species, candidate.battle.profiles,
                                             "cpu", mode, typing)
                install(stack, candidate, model_course)

                def replay_preview(decision, seat, evidence):
                    if decision.phase == PREVIEW:
                        model_course.local.observe(decision)
                        model_course.channel.receive(decision, seat, evidence)
                        return course(decision)
                    return candidate.choose_with_public_history(decision, seat, evidence)

                stack.enter_context(patch.object(course, "choose_with_public_history", replay_preview))
            elif getattr(args, "public_reply_study", None):
                from .reply_public_runtime import ReplyReview, attach

                if public_reply is None:
                    public_reply = ReplyReview(args.public_reply_study)
                reply_counts = Counter()
                stack.enter_context(attach(candidate.battle, public_reply, reply_counts,
                                           act=intervention_arm == PUBLIC_REPLY_ARM))
            elif args.opponent_checkpoint:
                from .entity_reply_prior import PublicEntityReplies, attach

                opponent_model = PublicEntityReplies(args.opponent_checkpoint, args.source, args.runtime, CATALOG, cards)
                stack.enter_context(attach(candidate.battle, opponent_model))
            elif args.position_model:
                stack.enter_context(position_value(candidate.battle, cards, args.position_model))
            elif args.opening_world_screen:
                stack.enter_context(opening_world_screen.attach(candidate.battle))
            else:
                stack.enter_context(reply_guard.attach(candidate.battle))
            if isinstance(foe, PivotOpponent):
                native_setup = foe.choose_setup

                def retain_setup_observations(decision):
                    native_setup(decision)
                    return replay(decision)

                stack.enter_context(patch.object(foe, "choose_setup", retain_setup_observations))
            else:
                foe = replay
            result = original_play(experiment, catalog, seed, seat, enemy, foe, indexed, course)
            if finalist_counts is not None:
                result["finalist_metrics"] = dict(finalist_counts)
            if reply_counts is not None:
                result["public_reply_metrics"] = dict(reply_counts)
            if model_course is not None:
                result["typed_proposer"] = dict(model_course.metrics)
            if review is not None:
                result["native_preview" if args.native_preview else "reserves"] = dict(review.counts)
                if args.native_preview:
                    result["preview_selection"] = review.selection
                if cross_check is not None:
                    result["preview_cross_check"] = cross_check.result
                result["clocks"][seat][PREVIEW][0] += preview_ms
            if enemy == champions_lab_opponent.SEARCH:
                result["external_policy"] = dict(foe.metrics)
        if result["roster"] != rosters or result["lineups"][rival_seat] != lineups[rival_seat]:
            raise RuntimeError("A shared Draft or rival Preview differed")
        if not preview_ablation and result["lineups"] != lineups:
            raise RuntimeError("A recorded Preview differed in the Battle-only experiment")
        if args.preview_reserves and result["lineups"][seat]["leads"] != lineups[seat]["leads"]:
            raise RuntimeError("A reserve-only candidate changed the recorded ordered leads")
        result["fixed_opening"] = not preview_ablation
        return result

    with ExitStack() as stack:
        if getattr(args, "finalist_terminal_probe", False):
            from .battle_finalist_matrix import MatrixWorker

            probe_worker = stack.enter_context(MatrixWorker())
            probe_worker.call("configure", cards=cards)
        if rival == ABRA:
            engine = stack.enter_context(AbraEngine(args.abra_source))

            def opponent(name, seed, profiles, pivot):
                if name == ABRA:
                    return AbraCourse(engine, args.parser_source, args.parser_runtime, cards, profiles)
                return original_opponent(name, seed, profiles, pivot)

            stack.enter_context(patch.object(lab85, "opponent", opponent))
        elif rival == champions_lab_opponent.SEARCH:
            engine = stack.enter_context(ArenaEngine(args.lab_runtime, args.quicksilver, bridge=champions_lab_opponent.BRIDGE))
            translator, rebuild = load_observer(args.quicksilver, args.ace_trainer)

            def external(name, seed, profiles, pivot):
                if name == rival:
                    return champions_lab_opponent.ChampionsLabCourse(engine, translator, rebuild, cards, profiles, rival)
                return original_opponent(name, seed, profiles, pivot)

            stack.enter_context(patch.object(lab85, "opponent", external))
        with patch.object(lab85, "play", capture):
            frozen, frozen_cpu = BASE_EVALUATE(root, cards, rival, args, "frozen", spec)
        arms, cpu = {"frozen": frozen}, frozen_cpu
        with patch.object(lab85, "play", play):
            for intervention_arm in args.arms[1:]:
                guarded, guarded_cpu = BASE_EVALUATE(root, cards, rival, args, "frozen", spec)
                if any(a["battle_seed"] != b["battle_seed"] or a["actor"] != b["actor"]
                       for a, b in zip(frozen, guarded, strict=True)):
                    raise RuntimeError("A recorded seat or Battle seed changed")
                arms[intervention_arm] = guarded
                cpu += guarded_cpu
    return arms, cpu


def lock(args, cards, spec):
    result = guard_snapshot(args, cards, spec, fixtures=args)
    if args.checkpoint:
        from .pikapro_search_study import snapshot

        native = snapshot(args, cards, spec, native=args)
        result.update({key: native[key] for key in ("native_checkpoint_files", "proposer")})
        if args.proposal_typing == "legacy":
            result["entity_policy"] = digest(Path(__file__).with_name("pikapro_entities.py"))
    if args.position_model:
        result["position_model"] = {str(args.position_model): digest(args.position_model)}
    if args.opening_world_screen:
        result["opening_world_screen"] = digest(Path(opening_world_screen.__file__))
    if getattr(args, "public_reply_study", None):
        from .reply_public_runtime import lock

        result["public_reply_study"] = lock(args.public_reply_study)
    matrix_heads = getattr(args, "finalist_matrix_heads", None)
    weights = getattr(args, "finalist_weights", None)
    effect = getattr(args, "finalist_effect", None)
    if getattr(args, "finalist_parallel_precision", False):
        from .battle_parallel_precision import DRAWS, EXTRA_SECONDS, LANES, TURN_LIMIT

        folder = Path(__file__).parent
        files = [folder / name for name in ("battle_parallel_precision.py", "battle_precision_data.py",
                 "battle_opportunity.py", "battle_finalists.py", "battle_finalist_probe.py",
                 "battle_finalist_matrix.py", "battle_finalist_matrix_worker.cjs")]
        files.extend(folder.parent / name for name in ("search.cjs", "planning_rollout.cjs",
                                                       "planning_interaction.cjs", "showdown.cjs"))
        result["battle_parallel_precision"] = {"files": {str(path): digest(path) for path in files},
            "arms": args.arms, "extra_clock_ms": 1000 * EXTRA_SECONDS, "workers_per_match": LANES,
            "draws_per_scenario": DRAWS, "last_turn": TURN_LIMIT, "shadow_retain_reference": True,
            "worker_pool_isolation": "one independent pool per game"}
    if getattr(args, "finalist_terminal_probe", False):
        folder = Path(__file__).parent
        found = [folder / name for name in ("battle_finalists.py", "battle_finalist_probe.py",
                     "battle_finalist_matrix.py", "battle_finalist_matrix_worker.cjs")]
        found.extend(folder.parent / name for name in ("search.cjs", "planning_rollout.cjs", "planning_interaction.cjs",
                                                       "showdown.cjs"))
        result["battle_finalist_probe"] = {"files": {str(path): digest(path) for path in found},
            "arms": args.arms, "clock_reserve_ms": 800, "shadow_retain_reference": True}
    if weights or matrix_heads or effect:
        from .pikapro_portable import machine_key, wheel

        folder = Path(__file__).parent
        models = weights or matrix_heads or [effect]
        files = [*models, *(path.parent / "config.json" for path in models),
                 *(folder / name for name in ("battle_finalists.py", "pikapro_entities.py", "pikapro_league.py",
                                               "pikapro_matches.py", "pikapro_parity.py", "pikapro_selfplay.py"))]
        if matrix_heads:
            files.extend(folder / name for name in ("battle_finalist_head.py", "battle_finalist_matrix.py",
                          "battle_finalist_matrix_fit.py", "battle_finalist_matrix_review.py"))
            for head in matrix_heads:
                body = Path(read(head.parent / "config.json")["start"])
                files.extend((body, body.parent / "config.json", head.parent.parent / "registration.json"))
        if effect:
            files.extend(folder / name for name in ("battle_action_effect_data.py", "battle_action_effect_review.py",
                         "battle_action_effect_train.py", "battle_horizon_train.py"))
        result["battle_finalists"] = {"files": {str(path): digest(path) for path in files},
             "native_wheel": wheel(args.source, machine_key())["sha256"], "arms": args.arms,
             "budget_control": "reserve 80 ms inside the frozen clock and project the same legal finalists",
             "reserve_runs_conditioned_shadow": bool(matrix_heads or effect)}
    if champions_lab_opponent.SEARCH in args.opponents:
        result["challenger_source"] = champions_lab_opponent.source_lock(
            args.lab_source, args.lab_runtime, args.quicksilver, args.ace_trainer, champions_lab_opponent.SEARCH)
    if args.opponent_checkpoint:
        folder = Path(__file__).parent
        files = [args.opponent_checkpoint, args.opponent_checkpoint.parent / "config.json",
                 args.source / "pikapro-0.2.0-cp310-abi3-win_amd64.whl"]
        files.extend(folder / name for name in ("entity_reply_prior.py", "pikapro_entities.py", "pikapro_matches.py",
                                                 "pikapro_parity.py", "pikapro_search_study.py", "pikapro_selfplay.py"))
        result["entity_opponent_prior"] = {str(path): digest(path) for path in files}
    if args.preview_reserves:
        source = Path(__file__).with_name("preview_reserves.py")
        result["preview_reserves"] = {source.name: digest(source)}
    if args.native_preview:
        from .native_preview_search import lock as native_lock

        world_counts = (4, 6) if SIX_WORLD_ARM in args.arms else (4,)
        result["native_preview"] = native_lock(args.source, args.native_preview_backend, world_counts) | {
            "device": args.native_preview_device}
        if CROSS_ARM in args.arms:
            source = Path(__file__).with_name("preview_cross_check.py")
            result["native_preview"]["cross_check"] = digest(source)
    return result | {
        "fixed_setup_source_sha256": digest(Path(__file__)),
        "fixed_setup": ("one freshly executed Draft and rival Preview per pool, opponent and seat"
                        if args.preview_reserves or args.native_preview else
                        "one freshly executed Draft/Preview per pool, opponent and seat"),
        "fixed_setup_inputs": "only public Draft, each player's own lineup and champion's own prior",
    }


def run(args):
    if (args.output.exists() or min(args.pairs, args.workers) < 1 or
            len(args.opponents) != len(set(args.opponents))):
        raise ValueError("Use a fresh output directory, distinct opponents and positive pools and workers")
    if "baseline70" in args.opponents and not (FROZEN_PACKAGE / "showdown.cjs").is_file():
        raise ValueError("Set POKEMON_FROZEN_BASELINE_PACKAGE to the archived 70 percent pokemon_agent directory")
    if champions_lab_opponent.SEARCH in args.opponents and (args.lab_source is None or args.lab_runtime is None):
        raise ValueError("Champions Lab requires its reviewed source and runtime")
    cards = read(CATALOG)
    spec = read(Path("checkpoints/research80/draft-bundles-candidate.json"))
    stage = "conditional Preview ablation" if args.preview_reserves or args.native_preview else "conditional Battle ablation"
    roots = range(args.seed, args.seed + args.pairs)
    pools = pools_for(cards, roots)
    if len(pools) != len(set(pools.values())) or any(
            not used_pools(cards, workspace).isdisjoint(pools.values())
            for workspace in (Path("."), *args.prior_workspace)):
        raise ValueError("The Battle-only study requires unused pools")
    if args.checkpoint:
        config = read(args.checkpoint.parent / "config.json")
        is_entity = config.get("architecture") == "entity"
        arm = "entity-proposal" if is_entity else "typed-proposal"
        args.proposal_typing = "legacy" if is_entity else "visible"
    elif args.opponent_checkpoint:
        arm = "entity-opponent-prior"
    elif args.position_model:
        arm = "learned-leaf"
    elif args.preview_reserves:
        arm = "preview-reserves"
    elif args.native_preview:
        arm = "native-preview"
    elif args.opening_world_screen:
        arm = "opening-two-world-screen"
    else:
        arm = "reply-guard"
    args.arms, args.lineup, args.deepseek = ["frozen", arm], args.teacher, None
    if getattr(args, "finalist_weights", None):
        names = [f"finalist-{path.parent.name}-{path.stem}" for path in args.finalist_weights]
        if len(set(names)) != len(names):
            raise ValueError("The finalist checkpoints need distinct folder and file names")
        args.arms = ["frozen", FINALIST_RESERVE_ARM, *names]
    if getattr(args, "finalist_matrix_heads", None):
        head_types = tuple(read(path.parent / "config.json")["arm"] for path in args.finalist_matrix_heads)
        if head_types != ("pooled", "conditioned"):
            raise ValueError("Supply the pooled and conditioned heads in that order")
        args.arms = ["frozen", FINALIST_RESERVE_ARM, *MATRIX_ARMS]
    if getattr(args, "finalist_terminal_probe", False):
        args.arms = ["frozen", FINALIST_RESERVE_ARM, TERMINAL_ARM]
    if getattr(args, "finalist_parallel_precision", False):
        args.arms = ["frozen", PARALLEL_SHADOW, PARALLEL_ARM]
    if getattr(args, "finalist_effect", None):
        args.arms = ["frozen", FINALIST_RESERVE_ARM, EFFECT_ARM]
    if getattr(args, "public_reply_study", None):
        args.arms = ["frozen", PUBLIC_REPLY_SHADOW, PUBLIC_REPLY_ARM]
    if args.native_preview_cross_check:
        args.arms.append(CROSS_ARM)
    if args.native_preview_six_worlds:
        args.arms.append(SIX_WORLD_ARM)
    locked = lock(args, cards, spec)
    save(args.output / "registration.json", {"pools": pools, "frozen": locked, "max_api_attempts": 0,
          "stage": stage})
    records = {arm: {str(root): {} for root in roots} for arm in args.arms}
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        pending = {executor.submit(evaluate, root, cards, rival, args, spec): (str(root), rival)
                   for root in roots for rival in args.opponents}
        for task in as_completed(pending):
            root, rival = pending[task]
            try:
                pairs, cpu = task.result()
            except Exception:
                for other in pending:
                    other.cancel()
                raise
            if pairs.keys() != records.keys() or any(len(pair) != len(SEATS) or
                    {game["actor"] for game in pair} != set(SEATS) for pair in pairs.values()):
                raise RuntimeError("A pool did not cover both seats")
            for arm_name, pair in pairs.items():
                records[arm_name][root][rival] = pair
            save(args.output / "batches" / f"{root}-{rival}.json", pairs | {"python_cpu": cpu})
            print(f"Completed {root} {rival}: {stage}", flush=True)
    if lock(args, cards, spec) != locked:
        raise RuntimeError("The Battle-only study inputs changed")
    report = {arm: {rival: summarize([row[rival] for row in data.values()]) for rival in args.opponents}
              for arm, data in records.items()}
    for arm_name in args.arms[1:]:
        for rival, row in report[arm_name].items():
            row["gain"] = paired_gain(records[arm_name], records["frozen"], rival)
            if arm_name == CROSS_ARM:
                row["cross_vs_native"] = paired_gain(records[arm_name], records[arm], rival)
            if arm_name == SIX_WORLD_ARM:
                row["six_vs_four"] = paired_gain(records[arm_name], records[arm], rival)
            if arm_name == EFFECT_ARM:
                row["effect_vs_shadow"] = paired_gain(records[arm_name], records[FINALIST_RESERVE_ARM], rival)
            if arm_name == PARALLEL_ARM:
                row["parallel_vs_shadow"] = paired_gain(records[arm_name], records[PARALLEL_SHADOW], rival)
            if arm_name == PUBLIC_REPLY_ARM:
                row["public_reply_vs_shadow"] = paired_gain(records[arm_name], records[PUBLIC_REPLY_SHADOW], rival)
    for rows in report.values():
        quicksilver80.print_report(rows)
    save(args.output / "matches.json", {"pools": pools, "records": records, "report": report,
         "stage": stage, "wall_seconds": perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ace-trainer", "quicksilver", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("abra-source", "parser-source", "parser-runtime", "lab-source", "lab-runtime", "source", "runtime"):
        parser.add_argument(f"--{name}", type=Path)
    intervention = parser.add_mutually_exclusive_group()
    for name in ("checkpoint", "opponent-checkpoint", "position-model"):
        intervention.add_argument(f"--{name}", type=Path)
    intervention.add_argument("--finalist-weights", type=Path, nargs="+")
    intervention.add_argument("--finalist-matrix-heads", type=Path, nargs=2, metavar=("POOLED", "CONDITIONED"))
    intervention.add_argument("--finalist-terminal-probe", action="store_true")
    intervention.add_argument("--finalist-parallel-precision", action="store_true")
    intervention.add_argument("--public-reply-study", type=Path)
    intervention.add_argument("--finalist-effect", type=Path)
    intervention.add_argument("--opening-world-screen", action="store_true")
    intervention.add_argument("--preview-reserves", action="store_true")
    intervention.add_argument("--native-preview", action="store_true")
    confirmation = parser.add_mutually_exclusive_group()
    confirmation.add_argument("--native-preview-cross-check", action="store_true")
    confirmation.add_argument("--native-preview-six-worlds", action="store_true")
    parser.add_argument("--native-preview-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native-preview-backend", choices=("serial", "batch"), default="serial")
    parser.add_argument("--teacher", type=Path, default=Path("checkpoints/research-learn80/preview-outcome-v1"))
    parser.add_argument("--opponents", nargs="+", choices=("baseline70", lab85.QUICKSILVER, "ace-code", "pivot-pressure", ABRA,
                        champions_lab_opponent.SEARCH), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prior-workspace", action="append", type=Path, default=[])
    args = parser.parse_args()
    if (args.native_preview_cross_check or args.native_preview_six_worlds) and not args.native_preview:
        parser.error("The Showdown cross-check and six-world menu require native Preview search")
    native = (args.checkpoint or args.opponent_checkpoint or args.native_preview or args.finalist_weights
              or args.finalist_matrix_heads or args.finalist_effect)
    if (bool(native), bool(args.source), bool(args.runtime)) not in ((False, False, False), (True, True, True)):
        parser.error("Provide the native checkpoint, source and runtime together")
    run(args)
