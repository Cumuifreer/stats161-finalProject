"""Benchmark the full Testing release against pinned public Quicksilver with native Jev."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
from random import Random
import subprocess
from time import perf_counter

from altruagent import DecisionContext

from .__main__ import _paired_win_ci, _percentile
from .chatgpt_oauth import MODEL as GPT, Session
from .draft_last_pick import other, sample_game
from .draft_league import pools_for, read
from .game import BATTLE, BATTLE_BANK, DECISION_LIMIT, DRAFT, GAME_TYPE, PREVIEW
from .paired_stats import exact_cluster_interval
from .paired_store85 import PairedStore, publish_json
from .quicksilver import QuicksilverOpponent, get_translator
from .release_assets import MANIFEST, PROJECT, digest
from .release_live import FullTestingAgent, check_assets
from .research_ai85.providers import FLASH, JEV, KEY_NAMES, credentials
from .sim import SEATS, Showdown, _draft, fingerprint, play_battle


OPPONENT = "quicksilver-jev-native"
DEFAULT_WORKERS = 6
FATAL_API = {"HTTP 401", "HTTP 402", "HTTP 403", "HTTP 429", "oauth_unavailable"}


class ReleaseSeat:
    needs_proxy_evidence = True
    needs_own_proposals = True

    def __init__(self, agent, translator, root, seat):
        self.agent = agent
        self.translator = translator
        self.context = DecisionContext(f"release-bench-{root}-{seat}", None, GAME_TYPE, seat, SEATS.index(seat))
        self.version = 0
        self.api = []
        self.counts = defaultdict(Counter)
        self.prior_counts = {}
        self.worker = agent.worker

    def __call__(self, decision):
        seat = self.context.agent_id
        obs = decision.observation
        raw = {"available_cards": obs["cards"], "rosters": {seat: obs["picked"], other(seat): obs["opponent_picked"]},
               "pick_number": obs["pick"]}
        legal = [self.translator._action(self.context.session_id, "draft_pick:" + row["card_id"], "Pick", row, obs["pick"])
                 for row in decision.actions]
        state = self.translator._new_state(self.context.session_id, DRAFT, raw, legal, obs["pick"],
                                           actor=seat, position=self.context.seat_position)
        return self.choose(state)

    def choose_with_public_history(self, decision, seat, packet):
        self.version += 1
        player = packet["own_proxy"]["pivot"]
        snapshot = {"sides": {seat: player, other(seat): {}}, "logs": {seat: packet["protocol_log"]}}
        clock = QuicksilverOpponent.clock(decision)
        if decision.phase == PREVIEW:
            state = self.translator.preview_state(self.context.session_id, snapshot, seat, version=self.version, clock=clock)
        else:
            state = self.translator.battle_state(self.context.session_id, snapshot, seat, self.version, clock=clock)
        return self.choose(state)

    def choose(self, state):
        action = self.agent.choose_action(state, self.context)
        self.api.extend(self.agent.last.get("api", ()))
        if self.worker is not self.agent.worker:
            self.worker = self.agent.worker
            self.prior_counts = {}
        for phase, counts in self.agent.last.get("counts", {}).items():
            before = self.prior_counts.get(phase, {})
            self.counts[phase].update({key: count - before.get(key, 0) for key, count in counts.items()})
            self.prior_counts[phase] = counts
        return action


def play(engine, assets, translator, cards, root, actor, *, trace_path=None, battle_model=FLASH):
    pool, first, battle_seed = sample_game(cards, root)
    opponent_seat = other(actor)
    ace = assets / "fixtures/ace-trainer"
    quicksilver = assets / "fixtures/quicksilver"
    banks = dict.fromkeys(SEATS, BATTLE_BANK)
    clocks = {seat: defaultdict(list) for seat in SEATS}
    events = {seat: Counter() for seat in SEATS}
    sources = Counter()
    timeout_rng = Random(f"strength-v1/{root}/clock")
    agent = FullTestingAgent(assets, battle_model=battle_model)
    if trace_path:
        agent.capture = None  # The benchmark records both seats and final battle events itself.
    cursor = 0

    def record(kind, **fields):
        with trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(kind=kind, match=f"{root}/{actor}", **fields)) + "\n")

    def observe(reply):
        nonlocal cursor
        log = reply["protocol_log"]
        if len(log) > cursor:
            record("events", events=log[cursor:])
            cursor = len(log)

    try:
        if trace_path:
            trace_path.unlink(missing_ok=True)
            record("start", actor=actor, first=first, battle_seed=battle_seed, pool=[card["card_id"] for card in pool])
        with QuicksilverOpponent(quicksilver, ace, jev=(JEV, 64)) as foe:
            foe.setup(root, opponent_seat, first)
            release = ReleaseSeat(agent, translator, root, actor)
            policies = {actor: release, opponent_seat: foe}

            def choose(seat, decision, view=None):
                phase = decision.phase
                api_offset = len(foe.api_records)
                left = min(DECISION_LIMIT[phase], banks[seat]) if phase == BATTLE else DECISION_LIMIT[phase]
                decision = replace(decision, seconds_left=left, bank_seconds_left=banks[seat] if phase == BATTLE else None)
                started = perf_counter()
                if seat == actor:
                    action = release(decision) if phase == DRAFT else release.choose_with_public_history(decision, seat, view["search"])
                    sources[f"{phase}:{agent.source}"] += 1
                else:
                    action = foe.choose(decision, view) if phase == BATTLE else foe.choose_setup(decision)
                elapsed = perf_counter() - started
                action = decision.validate(action)
                played = action
                anomaly = None
                clocks[seat][phase].append(round(elapsed * 1000, 3))
                if phase == BATTLE:
                    banks[seat] -= min(left, elapsed)
                    if banks[seat] <= 0:
                        events[seat]["bank_forfeit"] += 1
                        played, anomaly = None, "bank_forfeit"
                if anomaly is None and elapsed >= left:
                    events[seat][f"{phase}_timeout"] += 1
                    played, anomaly = timeout_rng.choice(decision.actions), "timeout"
                if trace_path:
                    last = agent.last if seat == actor else {"source": OPPONENT, "api": foe.api_records[api_offset:]}
                    observation = {"phase": phase, "observation": decision.observation}
                    record("decision", seat=seat, decision=observation, action=played, proposed=action if played != action else None,
                           anomaly=anomaly, source=last["source"], decision_ms=round(elapsed * 1000, 3),
                           api=last.get("api", []), battle_notes=last.get("battle_notes", {}),
                           decision_path=last.get("decision_path"),
                           forecast=agent.history.get("metadata") if phase == PREVIEW and seat == actor else None)
                return played

            rosters = _draft(pool, first, choose)
            winner = play_battle(engine, rosters, policies, root, battle_seed, choose,
                                 observe=observe if trace_path else None)
            if trace_path:
                record("end", winner=winner)
            for seat in SEATS:
                if len(clocks[seat][DRAFT]) != 6 or len(clocks[seat][PREVIEW]) != 1 or not clocks[seat][BATTLE]:
                    raise RuntimeError(f"Pool {root}, {seat}: incomplete phase coverage")
            return dict(actor=actor, winner=winner, first=first, battle_seed=battle_seed, clocks=clocks, events=events,
                        release_sources=sources, search_counts=release.counts, opponent_metrics=foe.metrics,
                        candidate_api=release.api, opponent_api=foe.api_records)
    finally:
        agent.close()


def play_pair(assets, cards, seed, trace_dir=None, *, battle_model=FLASH):
    translator = get_translator(assets / "fixtures/ace-trainer")
    with Showdown() as engine:
        return [play(engine, assets, translator, cards, seed, seat,
                     trace_path=trace_dir / f"{seed}-{seat}.jsonl" if trace_dir else None,
                     battle_model=battle_model) for seat in SEATS]


def report_pairs(pairs, battle_model=FLASH):
    games = [game for pair in pairs for game in pair]
    pool_wins = [sum(game["actor"] == game["winner"] for game in pair) for pair in pairs]
    report = dict(pairs=len(pairs), games=len(games), wins=sum(pool_wins), draws=sum(g["winner"] is None for g in games),
                  win_rate=sum(pool_wins) / len(games), paired_bootstrap_95=_paired_win_ci(pool_wins),
                  exact_cluster_95=exact_cluster_interval(pool_wins), pool_wins=dict(Counter(pool_wins)), illegal_actions=0)
    report["losses"] = len(games) - report["wins"] - report["draws"]
    report["release_sources"] = dict(sum((Counter(g["release_sources"]) for g in games), Counter()))
    report["opponent_metrics"] = dict(sum((Counter(g["opponent_metrics"]) for g in games), Counter()))
    report["search_counts"] = {
        phase: dict(sum((Counter(g["search_counts"].get(phase, {})) for g in games), Counter()))
        for phase in (DRAFT, "preview", "battle")
    }
    for side in ("candidate", "opponent"):
        seats = [g["actor"] if side == "candidate" else other(g["actor"]) for g in games]
        clock = report[side + "_clocks"] = {}
        for phase in DECISION_LIMIT:
            times = [ms for g, seat in zip(games, seats, strict=True) for ms in g["clocks"][seat][phase]]
            clock[phase] = dict(decisions=len(times), p95_ms=_percentile(times, .95), p99_ms=_percentile(times, .99))
        report[side + "_events"] = dict(sum((Counter(g["events"][seat]) for g, seat in zip(games, seats, strict=True)), Counter()))
        models = report[side + "_api"] = {}
        for model in ((JEV, battle_model) if side == "candidate" else (JEV,)):
            accepted_key = "accepted" if side == "candidate" else "eligible"
            records = [[call for call in g[side + "_api"] if call["model_requested"] == model] for g in games]
            calls = [call for row in records for call in row]
            accepted = [call for call in calls if call.get(accepted_key)]
            models[model] = dict(attempts=len(calls), accepted=len(accepted), changed=sum(
                bool(call.get("changed") or call.get("reordered")) for call in accepted),
                games_with_accepted=sum(any(call.get(accepted_key) for call in row) for row in records),
                accepted_by_phase=dict(Counter(call["phase"] for call in accepted)),
                outcomes=dict(Counter(call["outcome"] for call in calls)))
            if model == GPT:
                models[model]["billing"] = "chatgpt_plan"
                times = [call["seconds"] * 1000 for call in calls if "seconds" in call and not call.get("replayed")]
                models[model]["p95_ms"] = _percentile(times, .95)
            else:
                models[model]["estimated_peak_usd"] = sum(call.get("peak_usd", 0.) for call in calls)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[], help="Additional JSON registrations to exclude")
    parser.add_argument("--chatgpt", action="store_true", help="Use GPT via ChatGPT OAuth for Battle advice")
    args = parser.parse_args()
    if not (1 <= args.pairs <= 128 and args.workers >= 1):
        parser.error("Use 1–128 pairs and at least one worker")
    battle_model = GPT if args.chatgpt else FLASH
    if args.chatgpt:
        try:
            Session().require_connection()
        except ValueError as error:
            parser.error(str(error))
    names = [KEY_NAMES[model] for model in (JEV, battle_model) if model in KEY_NAMES]
    keys, _ = credentials(names, args.env_file)
    if missing := set(names) - keys.keys():
        parser.error("Configure " + ", ".join(sorted(missing)))
    os.environ.update(keys)
    usage_path = os.environ.pop("POKEMON_CONSOLE_USAGE_FILE", None)
    assets = check_assets()
    cards = read(assets / "data/historical_cards.json")
    pools = pools_for(cards, range(args.seed, args.seed + args.pairs))
    workers = min(args.pairs, args.workers)
    output = args.output.resolve()
    registration = output / "registration.json"
    runtime = dict(system=platform.system(), arch=platform.machine(), python=platform.python_version(),
                   node=subprocess.check_output(["node", "--version"], text=True).strip())
    definition = dict(pools=pools, workers=workers, opponent=OPPONENT, models=[JEV, battle_model], assets=digest(MANIFEST),
                      runtime=runtime,
                      sources={name: digest(Path(__file__).parent / name) for name in (
                          Path(__file__).name, "release_live.py", "release_runtime.py", "release_evidence.py", "sim.py",
                          "quicksilver.py", "showdown.cjs", "search.cjs", "search85.py", "public_planning.py",
                          "battle_validity.py", "research_ai85/study.py")})
    if args.chatgpt:
        for name in ("chatgpt_oauth.py", "chatgpt_adviser.py"):
            definition["sources"][name] = digest(Path(__file__).parent / name)
    if registration.exists():
        if read(registration) != definition:
            parser.error("Registered inputs differ. Use a new output directory")
    else:
        from .blind85 import used_pools

        excluded = used_pools(cards, PROJECT)
        for path in args.exclude:
            excluded.update(read(path)["pools"].values())
        if not excluded.isdisjoint(pools.values()):
            parser.error("Some card pools overlap a prior run. Use a fresh seed")
        output.mkdir(parents=True, exist_ok=True)
        publish_json(registration, definition)
    store = PairedStore(output / "batches", fingerprint(definition), pools, [OPPONENT])
    trace_dir = output / "battle"
    trace_dir.mkdir(exist_ok=True)
    completed, _ = store.recover()
    pending = [int(seed) for seed in pools if int(seed) not in completed]
    Random(args.seed ^ 0x762E).shuffle(pending)
    roots = iter(pending)
    candidate = f"Champion search + {GPT} (ChatGPT OAuth)" if args.chatgpt else "Full Testing release"
    print(f"{candidate} vs public Quicksilver + {JEV}: {len(pools)} pairs, {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as executor:
        jobs = {executor.submit(play_pair, assets, cards, root, trace_dir, battle_model=battle_model): root
                for _, root in zip(range(workers), roots)}
        while jobs:
            done, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for job in done:
                root, pair = jobs.pop(job), job.result()
                batch = {root: {OPPONENT: pair}}
                store.append(batch, 0.)
                completed.update(batch)
                if usage_path:
                    with Path(usage_path).open("a", encoding="utf-8") as out:
                        for game in pair:
                            for side in ("candidate", "opponent"):
                                for record in game[side + "_api"]:
                                    out.write(json.dumps(record | {"side": side, "seed": root}) + "\n")
                print(f"Completed {len(completed)}/{len(pools)} pairs (pool {root})", flush=True)
                for game in pair:
                    for call in (*game["candidate_api"], *game["opponent_api"]):
                        if call["outcome"] in FATAL_API:
                            raise RuntimeError(f"{call['model_requested']} unavailable: {call['outcome']}")
            for _, root in zip(done, roots):
                jobs[executor.submit(play_pair, assets, cards, root, trace_dir, battle_model=battle_model)] = root
    summary = report_pairs([completed[root][OPPONENT] for root in sorted(completed)], battle_model)
    qualified = (summary["opponent_api"][JEV]["games_with_accepted"] >= .95 * summary["games"]
                 and all(summary["candidate_api"][model]["games_with_accepted"] for model in (JEV, battle_model)))
    summary["api_qualified"] = qualified
    publish_json(output / "matches.json", {"pools": pools, "report": {OPPONENT: summary}})
    print(json.dumps(summary, ensure_ascii=True), flush=True)
    return 0 if qualified else 1


if __name__ == "__main__":
    raise SystemExit(main())
