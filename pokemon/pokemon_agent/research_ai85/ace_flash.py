"""Evaluate the pinned Ace policy with an experimental DeepSeek Flash provider."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

# The isolated opponent worker starts with its own checkout as the current directory.
if not __package__:
    sys.path[:0] = [str(Path.cwd()), str(Path(__file__).resolve().parents[2])]

from pokemon_agent import blind85, lab85, pivot, quicksilver80
from pokemon_agent.draft_leaf import CATALOG
from pokemon_agent.draft_league import pools_for, read, save
from pokemon_agent.planning_bench import paired_gain
from pokemon_agent.strength import ExternalPivot, summarize
from pokemon_agent.research_ai85 import study
from pokemon_agent.research_ai85.providers import FLASH, Service


class AceFlashOpponent(ExternalPivot):
    def __enter__(self):
        if self.code_only:
            self.process = subprocess.Popen(
                [sys.executable, "-IB", "-X", "utf8", str(Path(__file__).resolve()), "--ace-worker"],
                cwd=self.checkout, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
                env={name: os.environ[name] for name in ("SystemRoot", "DEEPSEEK_API_KEY",
                                                         "POKEMON_ACE_FLASH_ATTEMPTS") if name in os.environ},
            )
            self.api_records = []
            return self
        return super().__enter__()

    def setup(self, *args):
        if self.code_only:
            self.api_records.clear()
        return super().setup(*args)

    def _call(self, message):
        result = super()._call(message)
        if self.code_only:
            self.api_records.extend(result.get("api", ()))
        return result


def serve():
    from agent import agent as upstream
    from examples.llm.providers import ProviderError

    original = upstream.PokemonAgent
    key = os.environ.pop("DEEPSEEK_API_KEY")
    active = None
    protocol = sys.stdout

    class Provider(Service):
        def complete_structured(self, messages, schema_name, schema, *, timeout=None):
            cap = min(timeout if timeout is not None else 7., 7.)
            if cap < 1.5 or not self.available:
                raise ProviderError("Research provider budget exhausted")
            response = self.request(
                {"messages": [
                    {"role": "system", "content": "Return a JSON object matching this schema: " + json.dumps(schema)},
                    *messages,
                ], "response_format": {"type": "json_object"}, "thinking": {"type": "disabled"},
                 "temperature": .2, "max_tokens": 384},
                schema_name, cap,
            )
            try:
                result = json.loads(response["choices"][0]["message"]["content"])
                if isinstance(result, dict):
                    return result
            except (IndexError, KeyError, TypeError, ValueError):
                pass
            raise ProviderError(self.last_error or "Research provider did not return a JSON object")

    class Agent(original):
        def __init__(self, _provider):
            nonlocal active
            if active is not None:
                active.close()
            active = Provider(FLASH, key, limit=int(os.environ.get("POKEMON_ACE_FLASH_ATTEMPTS", "2")))
            super().__init__(active)

    class TraceLog(pivot.DecisionLog):
        def write(self, kind, **fields):
            if kind != "turn" or "code_row" in fields:
                super().write(kind, **fields)
            if kind in ("lineup", "turn") and active and active.records and fields.get("attempt_log"):
                last = active.records[-1]
                if "accepted" not in last:
                    accepted = bool(fields.get("answer")) and not fields.get("fallback", False)
                    last["accepted"] = accepted
                    if accepted and kind == "turn":
                        resolution = fields.get("resolution") or {}
                        row = resolution.get("row_played", resolution.get("row", 0))
                        last["nondefault"] = bool(row) or str(resolution.get("resolution", "")).startswith("override accepted")

    class Protocol:
        sent = 0
        provider = None

        def write(self, message):
            if message.strip():
                if self.provider is not active:
                    self.sent = 0
                    self.provider = active
                contents = json.loads(message)
                if active is not None:
                    contents["api"] = active.records[self.sent:]
                    self.sent = len(active.records)
                return protocol.write(json.dumps(contents))
            return protocol.write(message)

        def flush(self):
            return protocol.flush()

    with patch.object(upstream, "PokemonAgent", Agent), patch.object(pivot, "DecisionLog", TraceLog), \
            patch.object(sys, "stdout", Protocol()):
        try:
            pivot._run_worker()
        finally:
            if active is not None:
                active.close()


def evaluate(root, cards, args, spec, enhanced, our_arm="frozen"):
    if not enhanced:
        return study.evaluate_arm(root, cards, "ace-code", args, our_arm, spec)
    play = lab85.play

    def observed(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate):
        result = play(experiment, catalog, seed, seat, enemy, opponent, indexed, candidate)
        if enemy == "ace-code":
            result.update(opponent="ace-deepseek-flash-experimental", opponent_api=opponent.api_records.copy())
        return result

    with patch.object(lab85, "ExternalPivot", AceFlashOpponent), patch.object(lab85, "play", observed):
        return study.evaluate_arm(root, cards, "ace-code", args, our_arm, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ace-trainer", type=Path, required=True)
    parser.add_argument("--quicksilver", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path("checkpoints/research-learn80/preview-outcome-v1"))
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prior-workspace", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.pairs <= 24 or args.workers < 1:
        parser.error("Use fresh output, 1–24 pairs and positive worker count")
    args.deepseek = FLASH
    study.credential("DEEPSEEK_API_KEY")
    cards = read(CATALOG)
    roots = list(range(args.seed, args.seed + args.pairs))
    pools = pools_for(cards, roots)
    if any(not blind85.used_pools(cards, workspace).isdisjoint(pools.values())
           for workspace in (Path("."), *args.prior_workspace)):
        raise ValueError("Ace study requires new card pools")
    spec = read(Path("checkpoints/research80/draft-bundles-candidate.json"))
    rivals = ("ace-code", "ace-deepseek-flash-experimental")
    lock = quicksilver80.freeze(args.ace_trainer, args.quicksilver, spec, args.pairs, False, rivals, args.workers, cards)
    save(args.output / "registration.json",
         {"pools": pools, "local_match_fixture": lock, "file_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
          "experimental_provider": FLASH, "max_attempts": 4 * args.pairs})
    records = {root: {} for root in roots}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        jobs = {workers.submit(evaluate, root, cards, args, spec, bool(index)): (root, rival)
                for root in roots for index, rival in enumerate(rivals)}
        for result in as_completed(jobs):
            root, rival = jobs[result]
            games, python_cpu = result.result()
            records[root][rival] = games
            save(args.output / f"pair-{root}-{rival}.json", {"games": games, "python_cpu": python_cpu})
            print(f"completed {rival} pair on pool {root}", flush=True)
    report = {rival: summarize([row[rival] for row in records.values()]) for rival in rivals}
    quicksilver80.print_report(report)
    name = rivals[1]
    baseline = {str(root): {name: row["ace-code"]} for root, row in records.items()}
    gain = paired_gain(records, baseline, name)
    save(args.output / "matches.json", {"pools": pools, "records": records, "report": report, "matched_gap": gain,
                                      "wall_seconds": perf_counter() - start})


if __name__ == "__main__":
    if sys.argv[1:] == ["--ace-worker"]:
        serve()
    else:
        main()
