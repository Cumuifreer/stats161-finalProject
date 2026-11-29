from pathlib import Path
from shutil import which

import pytest

torch = pytest.importorskip("torch")

from pokemon_agent.draft_league import read
from pokemon_agent.battle_league import load_model
from pokemon_agent.game import BATTLE, Decision, ident, make_decision
from pokemon_agent.joint import BattleHistory
from pokemon_agent.release_assets import asset_root
from pokemon_agent.research_policy.abra_opponent import AbraCourse, AbraEngine, fingerprints as abra_fingerprints
from pokemon_agent.research_policy.champteams_opponent import ArenaEngine, ChampTeamsCourse, load_observer
from pokemon_agent.research_policy import champions_lab_opponent
from pokemon_agent.research_policy.ezpe_opponent import EzpeCourse, RUNTIME as EZPE_RUNTIME
from pokemon_agent.research_policy.jev_poke_opponent import JevPokeCourse, JevPokeEngine
from pokemon_agent.research_policy.legal_values import LegalActionValues
from pokemon_agent.research_policy.rotomai_opponent import RotomCourse, load_policy
from pokemon_agent.research_policy.scout_matches import SearchScout
from pokemon_agent.research_policy.showdown_brain_opponent import ShowdownBrainCourse, load_policy as load_brain
from pokemon_agent.research_policy.vgc_bench_checkpoint import choose_course_action, load_reviewed_actor
from pokemon_agent.research_policy.vgc_bench_observation import Observation, parser_fingerprints
from pokemon_agent.sim import FORMAT, SEATS, Showdown
from pokemon_agent.tactics import load_card_profiles


def test_vgc_bench_masks_duplicate_forced_switch_and_uses_request_only_move():
    switch = {"type": "switch", "species": "Pelipper"}
    wait = {"type": "pass"}
    move = {"type": "move", "move_id": "struggle", "target": 1}
    options = ({"slot_0": switch, "slot_1": wait}, {"slot_0": wait, "slot_1": switch},
               {"slot_0": switch, "slot_1": move})
    decision = Decision(BATTLE, {}, options)
    logits = torch.zeros(2, 107)
    logits[:, 1] = 100
    logits[1, 10] = 10
    assert choose_course_action(logits, decision, ["Pelipper"], [[], ["protect"]]) == options[2]
    assert choose_course_action(logits, Decision(BATTLE, {}, options[:2]),
                                ["Pelipper"], [[], []]) == options[0]


def same_public_start(cards):
    indexed = {ident(card["species"]): card for card in cards}
    public_teams = (["gholdengo", "porygon2", "arcanine", "ironhands", "dragonite", "lucario"],
                    ["cresselia", "fluttermane", "amoonguss", "basculegion", "gyarados", "dondozo"])
    rosters = {seat: [indexed[species] | {"gender": "N"} for species in team]
               for seat, team in zip(SEATS, public_teams, strict=True)}
    with Showdown() as engine:
        for reserve, seed in ((public_teams[1][2:4], [1, 2, 3, 4]), (public_teams[1][4:], [4, 3, 2, 1])):
            engine.call("start", format=FORMAT, seed=seed, rosters=rosters,
                        search_seats=["p1"], proxy_seats=["p1"], proposal_seats=["p1"])
            for seat, team in (("p1", public_teams[0][:4]), ("p2", public_teams[1][:2] + reserve)):
                reply = engine.call("choose", seat=seat, action={
                    "type": "select_lineup", "bring": team, "leads": team[:2],
                })
            yield next(item for item in reply["views"] if item["seat"] == "p1")


def test_vgc_observation_ignores_the_other_seats_hidden_bring_and_simulator_seed():
    local = Path(__file__).resolve().parents[3]
    source = local / "fixtures/vgc-bench-d79f953-review"
    runtime = local / "runtime-vgc-parser"
    if not which("node") or not (source / "bc-100.zip").is_file() or not runtime.is_dir():
        pytest.skip("requires the reviewed local VGC-Bench fixture and Showdown")
    parser_fingerprints(source, runtime)
    actor = load_reviewed_actor(source / "bc-100.zip")
    cards = read(Path(__file__).resolve().parents[1] / "data/historical_cards.json")
    indexed = {ident(card["species"]): card for card in cards}
    observations, actions = [], []
    with torch.inference_mode():
        for view in same_public_start(cards):
            proof = view["search"]
            observation = Observation(source, runtime)
            observation.update("p1", proof["own_proxy"]["pivot"] | {"protocol_log": proof["protocol_log"]}, indexed)
            tokens, team, moves = observation.encode()
            assert observation.sheet_cards == 6
            logits = actor(torch.from_numpy(tokens).unsqueeze(0))[0]
            decision = make_decision(BATTLE, view["raw"], view["templates"], "p1")
            actions.append(decision.validate(choose_course_action(logits, decision, team, moves)))
            observations.append(tokens)
    assert (observations[0] == observations[1]).all()
    assert actions[0] == actions[1]


def test_champteams_reconstructs_the_same_public_hypothesis_from_the_same_view():
    local = Path(__file__).resolve().parents[3]
    runtime = local / "runtime-champteams-arena"
    quicksilver = local / "fixtures/quicksilver-hok-public"
    if not which("node") or not (runtime / "manifest.json").is_file():
        pytest.skip("requires the reviewed local ChampTeams fixture and Showdown")
    translator, rebuild = load_observer(quicksilver, local / "fixtures/strength-ace-b74574a")
    cards = read(Path(__file__).resolve().parents[1] / "data/historical_cards.json")
    profiles = load_card_profiles(cards)
    actions = []
    with ArenaEngine(runtime, quicksilver) as engine:
        for view in same_public_start(cards):
            policy = ChampTeamsCourse(engine, translator, rebuild, cards, profiles)
            decision = make_decision(BATTLE, view["raw"], view["templates"], "p1")
            action = policy.choose_with_public_history(decision, "p1", view["search"])
            assert policy.metrics["native"] == 1
            actions.append(decision.validate(action))
    assert actions[0] == actions[1]


def test_champions_lab_search_uses_identical_inputs_when_the_real_hidden_bench_changes():
    local = Path(__file__).resolve().parents[3]
    source = local / "fixtures/champions-lab-09d5998-review"
    runtime = local / "runtime-champions-lab-09d5998"
    quicksilver = local / "fixtures/quicksilver-hok-public"
    if not which("node") or not (source / "calc-0.12.0.tgz").is_file() or not runtime.is_dir():
        pytest.skip("requires the reviewed native Champions Lab runtime")
    ace = local / "fixtures/strength-ace-b74574a"
    champions_lab_opponent.source_lock(source, runtime, quicksilver, ace, champions_lab_opponent.SEARCH)
    translator, rebuild = load_observer(quicksilver, ace)
    cards = read(Path(__file__).resolve().parents[1] / "data/historical_cards.json")
    profiles = load_card_profiles(cards)
    requests, actions = [], []

    with ArenaEngine(runtime, quicksilver, bridge=champions_lab_opponent.BRIDGE) as engine:
        original = engine.request

        def capture(request):
            requests.append(request)
            return original(request)

        engine.request = capture
        for view in same_public_start(cards):
            policy = champions_lab_opponent.ChampionsLabCourse(
                engine, translator, rebuild, cards, profiles, champions_lab_opponent.SEARCH)
            decision = make_decision(BATTLE, view["raw"], view["templates"], "p1")
            action = policy.choose_with_public_history(decision, "p1", view["search"])
            assert policy.metrics["native"] == policy.metrics["searched"] == 1
            actions.append(decision.validate(action))
    assert requests[0] == requests[1]
    assert actions[0] == actions[1]


def test_entity_reply_prior_ignores_real_hidden_bench_and_random_seed():
    from pokemon_agent.planning_bench import configure_worker
    from pokemon_agent.research_policy.entity_reply_prior import PublicEntityReplies
    from pokemon_agent.search import _key

    project = Path(__file__).resolve().parents[1]
    local = project.parents[1]
    source, runtime = local / "fixtures/pikapro-0.2.0-review", local / "runtime-pikapro-0.2.0"
    model = project / "checkpoints/policy-lab/pikapro-entity-league-entity-v1/update-360.pt"
    position_model = asset_root() / "checkpoints/public-planning-v1/value-v2.json"
    if not which("node") or not model.is_file() or not position_model.is_file() or not runtime.is_dir() or not source.is_dir():
        pytest.skip("requires the locked native model and local Showdown")
    catalog = project / "data/historical_cards.json"
    cards = read(catalog)
    own = ["gholdengo", "porygon2", "arcanine", "ironhands", "dragonite", "lucario"]
    foe = ["cresselia", "fluttermane", "amoonguss", "basculegion", "gyarados", "dondozo"]
    policy = PublicEntityReplies(model, source, runtime, catalog, cards)
    predictions = []
    with Showdown(public_search=True) as hypothesized:
        configure_worker(hypothesized, cards, position_model)
        for observed in same_public_start(cards):
            evidence = observed["search"]
            decision = make_decision(BATTLE, observed["raw"], observed["templates"], "p1")
            result = hypothesized.call("prepare", format=FORMAT, seat="p1", proxy_seat="p2", rosters=[own, foe],
                                       observation=decision.observation, lineups=[own[:4], foe[:4]], world=0,
                                       events=evidence["events"], own_pp=evidence["own_pp"])
            view = next(record for record in result["views"] if record["seat"] == "p2")
            enemy = make_decision(BATTLE, view["raw"], view["templates"], "p2")
            probabilities, mass = policy.forecast(enemy, "p2", foe, view, evidence["protocol_log"])
            assert probabilities and probabilities.keys() <= set(map(_key, enemy.actions))
            assert sum(probabilities.values()) == pytest.approx(1.)
            predictions.append((probabilities, mass))
    assert predictions[0] == predictions[1]


def test_finalist_projection_ignores_real_hidden_bench_and_random_seed():
    from pokemon_agent.research_policy.battle_finalists import native_options
    from pokemon_agent.research_policy.pikapro_portable import native
    from pokemon_agent.research_policy.pikapro_selfplay import shared_actions

    project = Path(__file__).resolve().parents[1]
    local = project.parents[1]
    source, runtime = local / "fixtures/pikapro-0.2.0-review", local / "runtime-pikapro-0.2.0"
    if not which("node") or not runtime.is_dir() or not source.is_dir():
        pytest.skip("requires the locked native runtime and Showdown")
    package, rl, _ = native(source, runtime)
    actions = shared_actions(package.ActionSpace("gen9vgc"))
    cards = read(project / "data/historical_cards.json")
    indexed = {ident(card["species"]): card for card in cards}
    own = ["gholdengo", "porygon2", "arcanine", "ironhands", "dragonite", "lucario"]
    decoded = []
    for observed in same_public_start(cards):
        decision = make_decision(BATTLE, observed["raw"], observed["templates"], "p1")
        obs, ids = native_options(rl, actions, indexed, own, "p1", observed["search"], decision.actions[:5])
        assert len(set(ids)) == 5
        decoded.append((obs, ids))
    assert decoded[0][1] == decoded[1][1]
    assert (decoded[0][0] == decoded[1][0]).all()


def test_search_leaf_labels_keep_the_regular_score_and_ignore_the_real_hidden_bench():
    from pokemon_agent.planning_bench import configure_worker
    from pokemon_agent.research_policy.public_leaf_data import LeafWorker

    model = asset_root() / "checkpoints/public-planning-v1/value-v2.json"
    if not which("node") or not model.is_file():
        pytest.skip("requires Showdown and the installed champion assets")
    project = Path(__file__).resolve().parents[1]
    cards = read(project / "data/historical_cards.json")
    own = ["gholdengo", "porygon2", "arcanine", "ironhands", "dragonite", "lucario"]
    foe = ["cresselia", "fluttermane", "amoonguss", "basculegion", "gyarados", "dondozo"]
    labeled = []
    with Showdown(public_search=True) as normal, LeafWorker() as research:
        for engine in (normal, research):
            configure_worker(engine, cards, model)
        for observed in same_public_start(cards):
            evidence = observed["search"]
            decision = make_decision(BATTLE, observed["raw"], observed["templates"], "p1")
            setup = dict(format=FORMAT, seat="p1", observation=decision.observation, rosters=[own, foe],
                         lineups=[own[:4], foe[:4]], events=evidence["events"], own_pp=evidence["own_pp"])
            prior, collected = (engine.call("prepare", **setup) for engine in (normal, research))
            assert collected["views"] == prior["views"]
            other = next(v for v in prior["views"] if v["seat"] == "p2")
            replies = make_decision(BATTLE, other["raw"], other["templates"], "p2").actions[:1]
            options = dict(seat="p1", ours=decision.actions[:2], replies=replies)
            seed = [2058, 4676, 5613, 8122]
            result = research.call("counterfactuals", **options, root_seed=seed, draws=[[173, 5, 13, 29]])["matrix"]
            ordinary = normal.call("evaluate", **options, seeds=[seed], planning=2, interaction=True,
                                   spread_hp=True, budget_ms=2000)["matrix"]
            for sample, reference in zip(result, ordinary, strict=True):
                leaves = sample[0]
                assert .38 * leaves[0]["score"] + .62 * leaves[-1]["score"] == pytest.approx(reference[0][0])
            labeled.append(result)
    assert labeled[0] == labeled[1]


def test_rotomai_actor_ignores_opponent_hidden_bring_and_simulator_seed():
    local = Path(__file__).resolve().parents[3]
    source = local / "fixtures/rotomai-3cdc430-review"
    runtime = local / "runtime-rotomai-v2"
    parser_source = local / "fixtures/vgc-bench-d79f953-review"
    parser_runtime = local / "runtime-vgc-parser"
    if not which("node") or not (source / "doubles_bc_vgc_v2.pt").is_file() or not runtime.is_dir():
        pytest.skip("requires the reviewed RotomAI checkpoint and Showdown")
    cards = read(Path(__file__).resolve().parents[1] / "data/historical_cards.json")
    profiles = load_card_profiles(cards)
    model = load_policy(source, runtime, parser_runtime, "bc")
    results = []
    for view in same_public_start(cards):
        decision = make_decision(BATTLE, view["raw"], view["templates"], "p1")
        policy = RotomCourse(model, parser_source, parser_runtime, profiles)
        action = policy.choose_with_public_history(decision, "p1", view["search"])
        assert policy.metrics["network_calls"] == 1
        results.append((decision.validate(action), policy.embed(policy.observation.battle)))
    assert results[0][0] == results[1][0]
    assert (results[0][1] == results[1][1]).all()


def test_ezpe_outcome_scorer_only_uses_the_reconstructed_public_world():
    local = Path(__file__).resolve().parents[3]
    runtime, quicksilver = local / "runtime-ezpe-v1", local / "fixtures/quicksilver-hok-public"
    if not which("node") or not (runtime / "manifest.json").is_file():
        pytest.skip("requires the reviewed local EZPE scorer and Showdown")
    cards = read(Path(__file__).resolve().parents[1] / "data/historical_cards.json")
    profiles = load_card_profiles(cards, with_sets=True)
    translate, rebuild = load_observer(quicksilver, local / "fixtures/strength-ace-b74574a")
    results = []
    with ArenaEngine(runtime, quicksilver, bridge=EZPE_RUNTIME) as engine:
        for view in same_public_start(cards):
            policy = EzpeCourse(engine, translate, rebuild, cards, profiles)
            decision = make_decision(BATTLE, view["raw"], view["templates"], "p1")
            action = policy.choose_with_public_history(decision, "p1", view["search"])
            assert policy.metrics["native"] == 1
            assert policy.metrics["evaluated"] > 0
            results.append(decision.validate(action))
    assert results[0] == results[1]


def test_showdown_brain_uses_the_same_native_action_with_hidden_bench_and_seed_changed():
    local = Path(__file__).resolve().parents[3]
    source = local / "fixtures/showdown-brain-a8b4e1a-review"
    runtime = local / "runtime-showdown-brain-v3"
    parser_source = local / "fixtures/vgc-bench-d79f953-review"
    parser_runtime = local / "runtime-vgc-parser"
    if not which("node") or not runtime.is_dir() or not parser_runtime.is_dir():
        pytest.skip("requires the reviewed Showdown Brain model and offline parser")
    cards = read(Path(__file__).resolve().parents[1] / "data/historical_cards.json")
    profiles = load_card_profiles(cards)
    components = load_brain(source, runtime, parser_runtime)
    actions = []
    for view in same_public_start(cards):
        opponent = ShowdownBrainCourse(components, parser_source, parser_runtime, profiles)
        decision = make_decision(BATTLE, view["raw"], view["templates"], "p1")
        action = opponent.choose_with_public_history(decision, "p1", view["search"])
        assert opponent.metrics["native_choices"] == 1, opponent.policy._log.getvalue()
        assert opponent.metrics["candidate_error_slots"] == 0, opponent.policy._log.getvalue()
        actions.append(decision.validate(action))
    assert actions[0] == actions[1]


def test_abra_preserves_legal_action_when_hidden_bring_and_rng_change():
    local = Path(__file__).resolve().parents[3]
    source = local / "fixtures/abra-cc54b90-review"
    parser_source = local / "fixtures/vgc-bench-d79f953-review"
    parser_runtime = local / "runtime-vgc-parser"
    if not which("node") or not (source / "solver/mag/model/mag-v1.json").is_file() or not parser_runtime.is_dir():
        pytest.skip("requires reviewed ABRA weights, Showdown and the offline parser")
    abra_fingerprints(source, parser_source, parser_runtime)
    cards = read(Path(__file__).resolve().parents[1] / "data/historical_cards.json")
    profiles = load_card_profiles(cards)
    observations, actions = [], []
    with AbraEngine(source) as engine:
        for view in same_public_start(cards):
            policy = AbraCourse(engine, parser_source, parser_runtime, cards, profiles)
            decision = make_decision(BATTLE, view["raw"], view["templates"], "p1")
            observations.append(policy.observe_row("p1", view["search"]))
            action = policy.choose_with_public_history(decision, "p1", view["search"])
            assert policy.metrics["native"] == 1 and policy.metrics["worker_errors"] == 0
            assert policy.metrics["legal_actions_mapped"] > 0
            actions.append(decision.validate(action))
    assert observations[0] == observations[1]
    assert actions[0] == actions[1]


def test_jev_poke_provider_payload_ignores_hidden_bring_and_rng():
    project = Path(__file__).resolve().parents[1]
    runtime = project.parents[1] / "runtime-jev-poke-9dd680a"
    if not which("node") or not (runtime / "manifest.json").is_file():
        pytest.skip("requires the reviewed Jev-Poke source and local Showdown")
    cards = read(project / "data/historical_cards.json")
    profiles = load_card_profiles(cards)

    class Capture:
        available = True

        def request(self, body, phase, timeout):
            self.body = body
            answers = {}
            for name, question in body["questions"].items():
                if question["type"] == "choice":
                    choice = next(iter(question["criteria"]))
                    answers[name] = {"type": "choice", "choice": choice, "probabilities": {choice: 1.}}
            return {"answers": answers}

    requests, actions = [], []
    with JevPokeEngine(runtime) as engine:
        for view in same_public_start(cards):
            capture = Capture()
            decision = make_decision(BATTLE, view["raw"], view["templates"], "p1")
            policy = JevPokeCourse(engine, profiles, capture)
            actions.append(decision.validate(policy.choose_with_public_history(decision, "p1", view["search"])))
            assert capture.body["questions"]
            requests.append(capture.body)
    assert requests[0] == requests[1]
    assert actions[0] == actions[1]


def test_finalist_values_cover_actions_outside_the_old_model_prefix():
    project = Path(__file__).resolve().parents[1]
    checkpoint = project / "checkpoints/policy-lab/population-fit-large-v1"
    if not which("node") or not (checkpoint / "state_dict.pt").is_file():
        pytest.skip("requires the population checkpoint and Showdown")
    cards = read(project / "data/historical_cards.json")
    profiles = load_card_profiles(cards, with_sets=True)
    model = load_model(checkpoint, cards)
    controls = same_public_start(cards)
    try:
        view = next(controls)
        decision = make_decision(BATTLE, view["raw"], view["templates"], "p1")
        original = SearchScout(profiles, model)
        _, baseline, prefix = original.infer(decision, BattleHistory())
        exact = LegalActionValues(profiles, model)
        exact.prepare(decision, BattleHistory())
        assert exact.menu == prefix
        assert len(decision.actions) > len(prefix)
        values = torch.tensor(exact.values(decision.actions)).sigmoid()
        indices = [decision.actions.index(action) for action in prefix]
        assert torch.isfinite(values).all()
        torch.testing.assert_close(values[indices], baseline, rtol=1e-5, atol=1e-6)
    finally:
        controls.close()
