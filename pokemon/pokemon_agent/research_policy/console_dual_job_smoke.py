"""Run a real offline Benchmark beside a local Testing-process fixture."""

import argparse
import asyncio
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import psutil
from textual.widgets import Input, Static, TabbedContent

from ..blind85 import used_pools
from ..console_jobs import ABRA, KEYS, benchmark_args, launch
from ..draft_leaf import CATALOG
from ..draft_league import pools_for, read, save
from ..testing_console import PokemonConsole


FIXTURE_KEY = "console-local-fixture-credentials"
TESTING_FIXTURE = """
import json, os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(90)"])
print("fixture child", child.pid, flush=True)
print("fixture redaction", os.environ["ALTRUAGENT_OFFICIAL_AGENT_KEY"], flush=True)
print(json.dumps({"console": "model", "label": "Offline fixture", "state": "loaded"}), flush=True)
print(json.dumps({"console": "testing", "state": "Fixture running"}), flush=True)
time.sleep(90)
"""


async def until(pilot, condition, seconds=30):
    deadline = perf_counter() + seconds
    while not condition():
        if perf_counter() >= deadline:
            raise TimeoutError("A console step did not finish")
        await pilot.pause(.10)


async def exercise(project, output, seed, pairs, fixtures=None):
    def local_launch(cwd, folder, args, env, label):
        if args[:2] == ["-m", "pokemon_agent.console_worker"]:
            return launch(cwd, folder, ["-c", TESTING_FIXTURE], env, label)
        # Exercise process coexistence with an offline CLI benchmark.
        version, opponent = ("champion", ABRA) if fixtures else ("joint", "tactical")
        offline_args = benchmark_args(version, opponent, pairs, seed, folder, cwd, fixtures)
        offline_env = {name: value for name, value in env.items() if name not in KEYS}
        return launch(cwd, folder, offline_args, offline_env, label)

    app = PokemonConsole(project, output / "fixture.env", launcher=local_launch)
    began = perf_counter()
    async with app.run_test(size=(116, 44)) as pilot:
        tab = app.query_one(TabbedContent)
        await pilot.pause()
        if not await pilot.click("#testing-start"):
            raise RuntimeError("The Testing fixture did not start")
        await until(pilot, lambda: app.runs.get("testing") and "Offline fixture" in app.runs["testing"].model)
        testing = app.runs["testing"]
        tab.active = "bench-tab"
        app.query_one("#pairs", Input).value = str(pairs)
        app.query_one("#seed", Input).value = str(seed)
        await pilot.pause()
        if not await pilot.click("#bench-start"):
            raise RuntimeError("The offline Benchmark did not start")
        await until(pilot, lambda: app.runs.get("bench") is not None)
        bench = app.runs["bench"]
        tab.active = "testing-tab"
        await pilot.pause()
        overlapped = bench.process.poll() is None and testing.process.poll() is None
        if not overlapped or not await pilot.click("#testing-stop"):
            raise RuntimeError("Both jobs must exist when Testing is stopped")
        await until(pilot, lambda: testing.process.poll() is not None and testing.phase == "Stopped")
        live_status = None
        if fixtures:
            def displayed():
                if "completed games" in str(app.query_one("#status", Static).render()):
                    return True
                if bench.process.poll() is not None:
                    raise RuntimeError(f"Benchmark exited before its first live batch. See {bench.folder / 'run.log'}")
                return False

            await until(pilot, displayed, seconds=360)
            live_status = str(app.query_one("#status", Static).render())
        await until(pilot, lambda: bench.process.poll() == 0 and bench.reader is not None
                    and not bench.reader.is_alive(), seconds=360 if fixtures else 60)
        await pilot.pause(.25)
        status = str(app.query_one("#status", Static).render())
        scores = bench.telemetry.finish_benchmark(bench.folder)
        if not scores or scores[0][2] != 2 * pairs or "exact cluster" not in status:
            raise RuntimeError("The completed Benchmark result did not reach the UI")
        log = (testing.folder / "run.log").read_text("utf-8")
        child = int(next(line.split()[-1] for line in log.splitlines() if line.startswith("fixture child ")))
        if psutil.pid_exists(child) or FIXTURE_KEY in log or "fixture redaction [redacted]" not in log:
            raise RuntimeError("The Testing process tree or credential redaction failed")
        return {"overlapped": overlapped, "testing_stopped": True, "fixture_descendant_stopped": True,
                "synthetic_key_redacted": True, "bench_return_code": bench.process.returncode,
                "testing_folder": str(testing.folder), "bench_folder": str(bench.folder),
                "scores": scores, "status": status, "live_status": live_status,
                "recorded_games": bench.telemetry.completed_games, "elapsed_seconds": perf_counter() - began}


def run(args):
    if args.output.exists() or not 2 <= args.pairs <= 128:
        raise ValueError("Use a new output and 2–128 pairs")
    cards = read(CATALOG)
    pools = pools_for(cards, range(args.seed, args.seed + args.pairs))
    if any(not used_pools(cards, path).isdisjoint(pools.values()) for path in (Path("."), *args.prior_workspace)):
        raise ValueError("Use previously unused Benchmark pools")
    pool_key = "requested_pool_fingerprints" if args.fixtures else "pools"
    save(args.output / "registration.json", {pool_key: pools, "testing": "offline child-process fixture",
         "benchmark": ["frozen", ABRA] if args.fixtures else ["joint", "tactical"],
         "acceptance_pools_sampled": 0, "api_attempts": 0})
    safe = {key: value for key, value in os.environ.items() if key not in KEYS}
    with patch.dict(os.environ, safe | dict.fromkeys(KEYS[:3], FIXTURE_KEY), clear=True):
        result = asyncio.run(exercise(Path.cwd(), args.output, args.seed, args.pairs, args.fixtures))
    save(args.output / "report.json", result | {"pools": pools})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--fixtures", type=Path, help="run the actual frozen-vs-ABRA benchmark from reviewed fixtures")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, default=32)
    run(parser.parse_args())
