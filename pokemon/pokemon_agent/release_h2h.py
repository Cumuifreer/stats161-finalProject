"""Local head-to-head: two versions of the full release play each other, one game at a time.

Each side runs its own release worker from its own project folder (for example a git worktree of an
older commit), so the two sides really use different code. Every card pool is played twice with the
seats swapped, which cancels most of the luck of the draft order and the pool.

Example:
    python -m pokemon_agent.release_h2h --b ../../h2h-original/pokemon --label-b original \
        --pairs 10 --seed 7100 --output captures/h2h/v5-vs-original
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
from queue import Queue
from random import Random
import subprocess
import sys
from threading import Thread
from time import perf_counter, strftime

from .__main__ import _paired_win_ci, _percentile
from .draft_last_pick import other, sample_game
from .draft_league import read
from .game import BATTLE, BATTLE_BANK, DECISION_LIMIT, DRAFT, PREVIEW
from .paired_stats import exact_cluster_interval
from .quicksilver import get_translator
from .release_assets import PROJECT
from .release_bench import ReleaseSeat
from .release_live import BoundedWorker, FullTestingAgent, check_assets
from .research_ai85.providers import FLASH, JEV, KEY_NAMES, credential_files, credentials
from .sim import SEATS, Showdown, _draft, play_battle

TOGGLES = ("POKEMON_MOVE_BUDGET", "POKEMON_WORLDS", "POKEMON_PREVIEW_LLM", "POKEMON_DRAFT_LLM", "POKEMON_SPEED_ADVICE",
           "POKEMON_SEEDS")
FALLBACKS = ("timeout_fallback", "worker_error_fallback", "clock_fallback")


def load_toggles(env_file):
    """Read the optional POKEMON_* switches from the same .env files that hold the keys."""
    from dotenv import dotenv_values

    found = {}
    for _, path in credential_files(PROJECT, env_file):
        if path.is_file():
            for name, value in dotenv_values(path, interpolate=False).items():
                if name in TOGGLES and value and name not in found:
                    found[name] = value.strip()
    return found


def worker_for(project, env):
    """A BoundedWorker that runs release_runtime from another project folder with its own environment."""
    project = Path(project).resolve()

    class SideWorker(BoundedWorker):
        def __init__(self, assets):
            self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", "pokemon_agent.release_runtime", str(assets)],
                cwd=project, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
            )
            self.requests, self.replies = Queue(), Queue()
            self.reader = Thread(target=self._exchange, daemon=True)
            self.reader.start()

    return SideWorker


def code_location(project, env):
    """Where pokemon_agent is imported from when Python starts inside this folder."""
    return subprocess.check_output(
        [sys.executable, "-c", "import pokemon_agent, os; print(os.path.dirname(pokemon_agent.__file__))"],
        cwd=project, env=env, text=True).strip()


def play(engine, assets, translator, cards, root, a_seat, sides, log_dir=None):
    """One game. sides = {"A": (label, worker_type), "B": (...)}; side A sits in a_seat.

    With log_dir, every decision of each side is written to log_dir/<pool>-A<seat>-<side>.jsonl in the
    same format as the Testing console capture, so the usual analysis scripts can read it."""
    pool, first, battle_seed = sample_game(cards, root)
    seat_side = {a_seat: "A", other(a_seat): "B"}
    banks = dict.fromkeys(SEATS, BATTLE_BANK)
    clocks = {seat: defaultdict(list) for seat in SEATS}
    events = {seat: Counter() for seat in SEATS}
    sources = {seat: Counter() for seat in SEATS}
    timeout_rng = Random(f"h2h/{root}/clock")
    agents = {seat: FullTestingAgent(assets, worker_type=sides[seat_side[seat]][1]) for seat in SEATS}
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        for seat in SEATS:
            path = log_dir / f"{root}-A{a_seat}-{seat_side[seat]}.jsonl"
            path.unlink(missing_ok=True)  # a rerun of an unfinished game starts its log fresh
            agents[seat].capture = path
    try:
        policies = {seat: ReleaseSeat(agents[seat], translator, f"{root}-{seat_side[seat]}", seat) for seat in SEATS}

        def choose(seat, decision, view=None):
            phase = decision.phase
            left = min(DECISION_LIMIT[phase], banks[seat]) if phase == BATTLE else DECISION_LIMIT[phase]
            decision = replace(decision, seconds_left=left, bank_seconds_left=banks[seat] if phase == BATTLE else None)
            started = perf_counter()
            seat_policy = policies[seat]
            if phase == DRAFT:
                action = seat_policy(decision)
            else:
                action = seat_policy.choose_with_public_history(decision, seat, view["search"])
            sources[seat][f"{phase}:{agents[seat].source}"] += 1
            elapsed = perf_counter() - started
            action = decision.validate(action)
            clocks[seat][phase].append(round(elapsed * 1000, 1))
            if phase == BATTLE:
                banks[seat] -= min(left, elapsed)
                if banks[seat] <= 0:
                    events[seat]["bank_forfeit"] += 1
                    return None
            if elapsed >= left:
                events[seat][f"{phase}_timeout"] += 1
                return timeout_rng.choice(decision.actions)
            return action

        rosters = _draft(pool, first, choose)
        winner = play_battle(engine, rosters, policies, root, battle_seed, choose)
        by_side = lambda table: {seat_side[seat]: table[seat] for seat in SEATS}  # noqa: E731
        api = {seat_side[seat]: policies[seat].api for seat in SEATS}
        return dict(seed=root, a_seat=a_seat, winner_side=seat_side.get(winner), winner=winner, first=first,
                    turns=len(clocks[a_seat][BATTLE]),
                    rosters={seat_side[seat]: rosters[seat] for seat in SEATS} if isinstance(rosters, dict) else None,
                    sources={k: dict(v) for k, v in by_side(sources).items()},
                    events={k: dict(v) for k, v in by_side(events).items()},
                    clocks={k: {p: v for p, v in c.items()} for k, c in by_side(clocks).items()},
                    counts={side: {p: dict(c) for p, c in policies[seat].counts.items()}
                            for seat, side in seat_side.items()},
                    usd={side: round(sum(call.get("peak_usd", 0.) for call in calls), 4) for side, calls in api.items()},
                    finished=strftime("%Y-%m-%d %H:%M:%S"))
    finally:
        for agent in agents.values():
            agent.close()


def summarize(games, labels):
    by_seed = defaultdict(dict)
    for game in games:
        by_seed[game["seed"]][game["a_seat"]] = game
    full = [pair for pair in by_seed.values() if len(pair) == 2]
    pool_wins = [sum(g["winner_side"] == "A" for g in pair.values()) for pair in full]
    a_wins = sum(g["winner_side"] == "A" for g in games)
    draws = sum(g["winner_side"] is None for g in games)
    out = dict(A=labels["A"], B=labels["B"], games=len(games), complete_pairs=len(full),
               A_wins=a_wins, B_wins=len(games) - a_wins - draws, draws=draws,
               A_win_rate=round(a_wins / len(games), 3) if games else None,
               A_win_rate_as_p1=None, A_win_rate_as_p2=None,
               paired_bootstrap_95=_paired_win_ci(pool_wins), exact_cluster_95=exact_cluster_interval(pool_wins)
               if pool_wins else None, pool_results=dict(Counter(pool_wins)),
               mean_turns=round(sum(g["turns"] for g in games) / len(games), 1) if games else None)
    for seat, key in zip(SEATS, ("A_win_rate_as_p1", "A_win_rate_as_p2")):
        rows = [g for g in games if g["a_seat"] == seat]
        out[key] = f"{sum(g['winner_side'] == 'A' for g in rows)}/{len(rows)}"
    for side in ("A", "B"):
        sources = sum((Counter(g["sources"][side]) for g in games), Counter())
        out[side + "_fallbacks"] = {k: v for k, v in sources.items() if any(k.endswith(f) for f in FALLBACKS)}
        out[side + "_events"] = dict(sum((Counter(g["events"][side]) for g in games), Counter()))
        out[side + "_sources"] = dict(sorted(sources.items()))
        battle = [ms for g in games for ms in g["clocks"][side].get(BATTLE, ())]
        preview = [ms for g in games for ms in g["clocks"][side].get(PREVIEW, ())]
        out[side + "_battle_ms"] = dict(p50=_percentile(battle, .5), p95=_percentile(battle, .95))
        out[side + "_preview_ms_max"] = max(preview, default=None)
        out[side + "_usd"] = round(sum(g["usd"][side] for g in games), 3)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, default=PROJECT, help="pokemon/ folder of side A (default: this one)")
    parser.add_argument("--b", type=Path, required=True, help="pokemon/ folder of side B")
    parser.add_argument("--label-a", default="current")
    parser.add_argument("--label-b", default="other")
    parser.add_argument("--b-toggles", action="store_true",
                        help="also give side B the POKEMON_* switches from .env (default: side B runs without them)")
    parser.add_argument("--b-unset", action="append", default=[], metavar="NAME",
                        help="with --b-toggles: switch that side B does NOT get (repeatable), e.g. POKEMON_DRAFT_LLM")
    parser.add_argument("--seed", type=int, default=7100)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--report", action="store_true", help="only print the summary of games already played")
    args = parser.parse_args()

    output = args.output.resolve()
    results = output / "games.jsonl"
    labels = {"A": args.label_a, "B": args.label_b}
    games = [json.loads(line) for line in results.open(encoding="utf-8")] if results.exists() else []
    if args.report:
        print(json.dumps(summarize(games, labels), indent=2))
        return 0

    names = [KEY_NAMES[model] for model in (JEV, FLASH)]
    keys, _ = credentials(names, args.env_file)
    if missing := set(names) - keys.keys():
        parser.error("Configure " + ", ".join(sorted(missing)))
    os.environ.update(keys)
    os.environ.pop("POKEMON_CONSOLE_USAGE_FILE", None)
    assets = check_assets()
    os.environ["POKEMON_RELEASE_ASSETS"] = str(assets)  # both sides share one verified asset bundle
    toggles = load_toggles(args.env_file)
    env_a = {**os.environ, **toggles}
    env_b = {k: v for k, v in os.environ.items() if k not in TOGGLES}
    if args.b_toggles:
        env_b.update({k: v for k, v in toggles.items() if k not in args.b_unset})

    folders = {"A": args.a.resolve(), "B": args.b.resolve()}
    for side, env in (("A", env_a), ("B", env_b)):
        folder = folders[side]
        if not (folder / "pokemon_agent/release_runtime.py").is_file():
            parser.error(f"{folder} is not a pokemon/ project folder")
        if not (folder / "node_modules/pokemon-showdown").exists():
            parser.error(f"{folder} has no node_modules (create the symlink described in the guide)")
        location = Path(code_location(folder, env)).resolve()
        if folder not in location.parents:
            parser.error(f"Side {side} would import code from {location}, not from {folder}")
        print(f"Side {side} = {labels[side]:<10} code: {location}", flush=True)
    print("Side A switches:", {k: env_a[k] for k in TOGGLES if k in env_a} or "none", flush=True)
    print("Side B switches:", {k: env_b[k] for k in TOGGLES if k in env_b} or "none", flush=True)

    cards = read(assets / "data/historical_cards.json")
    translator = get_translator(assets / "fixtures/ace-trainer")
    sides = {side: (labels[side], worker_for(folders[side], env)) for side, env in (("A", env_a), ("B", env_b))}
    done = {(g["seed"], g["a_seat"]) for g in games}
    plan = [(root, seat) for root in range(args.seed, args.seed + args.pairs) for seat in SEATS
            if (root, seat) not in done]
    output.mkdir(parents=True, exist_ok=True)
    print(f"{labels['A']} vs {labels['B']}: {len(done)} games already done, {len(plan)} to play", flush=True)
    with Showdown() as engine:
        for number, (root, a_seat) in enumerate(plan, 1):
            started = perf_counter()
            game = play(engine, assets, translator, cards, root, a_seat, sides, output / "decisions")
            with results.open("a", encoding="utf-8") as out:
                out.write(json.dumps(game, default=str) + "\n")
            games.append(game)
            a_wins = sum(g["winner_side"] == "A" for g in games)
            winner = labels.get(game["winner_side"], "draw")
            fallbacks = {side: sum(v for k, v in game["sources"][side].items() if any(k.endswith(f) for f in FALLBACKS))
                         for side in ("A", "B")}
            print(f"[{number}/{len(plan)}] pool {root} A={a_seat}: winner {winner}, {game['turns']} turns, "
                  f"{perf_counter() - started:.0f}s, fallbacks A={fallbacks['A']} B={fallbacks['B']} | "
                  f"total {labels['A']} {a_wins}-{len(games) - a_wins} {labels['B']}", flush=True)
    summary = summarize(games, labels)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
