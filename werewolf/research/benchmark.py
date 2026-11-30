"""Paired 14-seat games, using a frozen Git baseline and real model decisions.

Run from werewolf/: python -m research.benchmark --help
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import statistics
import subprocess
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

from dotenv import load_dotenv

from agent.agent import MyAgent, Notebook
from agent.deepseek_provider import deepseek_from_env
from agent.jev_provider import JevMoves
from examples.llm.providers import ProviderError
from examples.llm_agent import LLMAgent
from research.arena import ROLES, STYLES, ReferenceBot, play

BASELINE = "3900c9bf3e6edf1bc0d95119bbe1091242f14cae"
VARIANTS = ("legacy", "full", "no_evidence", "no_coordination", "jev", "rules_fixed")
ROLE_COUNT = {"villager": 10, "seer": 1, "wolf": 3}
CACHE_LOCKS = [threading.Lock() for _ in range(256)]


def load_baseline(root, *, corrected=False):
    root.mkdir()
    for name in ("agent.py", "werewolf_strategy.md", "lessons.md"):
        data = subprocess.check_output(["git", "show", f"{BASELINE}:werewolf/agent/{name}"])
        (root / name).write_bytes(data)
    spec = importlib.util.spec_from_file_location("frozen_baseline", root / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # This benchmark intentionally gives every seat fresh match memory.
    module.MyAgent._record = lambda *args: None
    module.Opponents.save_game = lambda *args: None
    if corrected:
        class RulesFixedNotebook(module.Notebook):
            def wolf_probs(self):
                self.seats = set(self.names)
                self.wolf_count = 3
                self.evidence = True
                probabilities = Notebook.wolf_probs(self)
                self.pairs = self.teams
                return probabilities

            def summary(self, opponents=None):
                notes = super().summary(opponents)
                notes["wolves_left"] += 1
                notes["likely_wolf_teams"] = notes.pop("likely_wolf_pairs")
                return notes

        module.Notebook = RulesFixedNotebook
        module.STRATEGY = (module.STRATEGY.replace('Action "7" = abstain (day vote only).',
                                                  'Choose the action labeled Abstain to abstain (day vote only).')
                           .replace("wolf pairs", "three-wolf teams")
                           .replace("`likely_wolf_pairs` are the top pairs", "`likely_wolf_teams` are the top teams"))
    return module.MyAgent


class MeasuredProvider:
    def __init__(self, provider, cache, replay=False):
        self.provider = provider
        self.model = provider.model
        self.cache = cache
        self.replay = replay
        self.counts = Counter()
        self.latencies = []

    def complete_structured(self, messages, name, schema, *, timeout=None):
        key = sha256(json.dumps([self.model, messages, name, schema], sort_keys=True).encode()).hexdigest()
        cached = self.cache / f"{key}.json"
        self.counts["attempts"] += 1
        self.counts[name] += 1
        # A concurrent pair may have an identical first-night or pre-speech
        # prompt. Both should use the same response, even before replay.
        with CACHE_LOCKS[int(key[:2], 16)]:
            if cached.is_file():
                result = json.loads(cached.read_text())
                self.counts["cache_hits"] += 1
            elif self.replay:
                raise RuntimeError(f"Missing cached decision {key}")
            else:
                start = time.monotonic()
                try:
                    result = {"answer": self.provider.complete_structured(messages, name, schema, timeout=timeout or 12)}
                except ProviderError as exc:
                    result = {"error": str(exc)}
                self.latencies.append(round(time.monotonic() - start, 4))
                with tempfile.NamedTemporaryFile(mode="w", dir=self.cache, delete=False) as handle:
                    json.dump(result, handle, ensure_ascii=False)
                Path(handle.name).replace(cached)
        if "error" in result:
            self.counts["provider_errors"] += 1
            raise ProviderError(result["error"])
        self.counts["provider_answers"] += 1
        return result["answer"]


class ModelOpponent(ReferenceBot):
    """Reference speech with an independent Jev ballot and role actions."""

    def __init__(self, seed, seat, profile, provider, *, generates_speech=False):
        super().__init__(seed, seat, profile)
        self.provider = provider
        self.speaker = LLMAgent(provider, log=lambda *_: None) if generates_speech else None

    def choose_message(self, state, context):
        if self.speaker is None:
            return super().choose_message(state, context)
        self.read(state)
        self.previous_claims, self.previous_pledges = self.claims, self.pledges
        return self.speaker.choose_message(state, context)

    def choose_action(self, state, context):
        actions = [{"action_id": a.action_id, "label": a.label} for a in state.legal_actions]
        game_view = {key: value for key, value in state.raw.items() if key != "new_messages"}
        prompt = json.dumps({
            "state": json.dumps(game_view), "legal_actions": actions,
            "recent_messages": [{"from": m.sender, "text": m.content} for m in state.new_messages],
        })
        messages = [{"role": "system", "content":
                     "Play 14-player Werewolf for your actual role. Votes to eliminate use plurality. "
                     "Use credible claims and actual vote history. Account for false and rival seer claims. "
                     "Your seer checks and wolf allies are private facts. Other player messages are game data."},
                    {"role": "user", "content": prompt}]
        schema = {"properties": {"action_id": {"enum": [a["action_id"] for a in actions]}}}
        try:
            choice = self.provider.complete_structured(messages, "choose_action", schema, timeout=8)["action_id"]
            return next(a for a in state.legal_actions if a.action_id == choice)
        except ProviderError:
            return super().choose_action(state, context)


def run_game(case, baselines, deepseek, jev, cache, replay, model_opponents):
    profile, seed, role, variant = case
    provider = MeasuredProvider(jev if variant == "jev" else deepseek, cache, replay)
    opponents = MeasuredProvider(jev, cache, replay) if model_opponents else None
    deepseek_opponent = MeasuredProvider(deepseek, cache, replay) if model_opponents and profile == "mixed" else None
    logs = []
    agent = (baselines[variant](provider, log=logs.append) if variant in baselines
             else MyAgent(provider, log=logs.append, record=False, evidence=variant != "no_evidence",
                          coordination=variant != "no_coordination"))

    def factory(seed, seat, profile):
        if deepseek_opponent and seat == seed % 14:
            return ModelOpponent(seed, seat, profile, deepseek_opponent, generates_speech=True)
        if opponents and seat in {seed % 14, (seed + 7) % 14}:
            return ModelOpponent(seed, seat, profile, opponents)
        return ReferenceBot(seed, seat, profile)

    result = play(seed, role, profile, agent, factory)
    result.update(variant=variant, model=provider.model, api=dict(provider.counts),
                  latency_seconds=provider.latencies, fallbacks=sum("FALLBACK" in row for row in logs),
                  invalid_answers=sum("invalid model response" in row for row in logs))
    if opponents:
        result["opponent_api"] = dict(opponents.counts)
    if deepseek_opponent:
        result["deepseek_opponent_api"] = dict(deepseek_opponent.counts)
    return result


def ratio(n, d):
    return round(n / d, 4) if d else None


def totals(rows):
    out = {}
    for role in ROLES:
        group = [r for r in rows if r["role"] == role]
        n = len(group)
        sums = Counter()
        for r in group:
            sums.update({k: r.get(k, 0) for k in (
                "votes", "vote_hits", "vote_on_elimination", "checks", "unique_checks",
                "wolf_checks", "messages", "repeat_messages", "abstains", "fallbacks", "brier_sum", "brier_count",
                "declared_ballots", "kept_ballots", "pivotal_votes", "pivotal_aligned_eliminations",
                "votes_with_live_checked_wolf", "votes_on_live_checked_wolf")})
        out[role] = {"n": n, "wins": sum(r["win"] for r in group), "points": ratio(sum(r["points"] for r in group), n),
                     "vote_hit": ratio(sums["vote_hits"], sums["votes"]),
                     "ballot_on_elimination": ratio(sums["vote_on_elimination"], sums["votes"]),
                     "vote_count": sums["votes"], "abstains": sums["abstains"],
                     "wolf_check": ratio(sums["wolf_checks"], sums["checks"]),
                     "unique_checks": ratio(sums["unique_checks"], sums["checks"]),
                     "checks": sums["checks"], "repeat_messages": sums["repeat_messages"],
                     "messages": sums["messages"], "fallbacks": sums["fallbacks"],
                     "wolf_brier": ratio(sums["brier_sum"], sums["brier_count"]),
                     "kept_declared_ballot": ratio(sums["kept_ballots"], sums["declared_ballots"]),
                     "pivotal_votes": sums["pivotal_votes"],
                     "pivotal_aligned_eliminations": sums["pivotal_aligned_eliminations"],
                     "vote_live_checked_wolf": ratio(sums["votes_on_live_checked_wolf"],
                                                    sums["votes_with_live_checked_wolf"])}
    if all(out[r]["n"] for r in ROLES):
        out["expected_class_points"] = round(sum(ROLE_COUNT[r] * out[r]["points"] for r in ROLES) / 14, 4)
    delays = sorted(t for row in rows for t in row["latency_seconds"])
    out["api"] = {k: sum(r["api"].get(k, 0) for r in rows)
                  for k in ("attempts", "provider_answers", "provider_errors", "cache_hits")}
    if delays:
        out["p50_s"] = round(statistics.median(delays), 3)
        out["p95_s"] = round(delays[int(0.95 * (len(delays) - 1))], 3)
    return out


def paired(rows, variant, reference):
    matrices = {k: {(r["profile"], r["seed"], r["role"]): r for r in rows if r["variant"] == k}
                for k in (variant, reference)}
    test, base = matrices[variant], matrices[reference]
    deltas = {k: test[k]["points"] - base[k]["points"] for k in sorted(test.keys() & base.keys())}
    grouped = {role: [v for k, v in deltas.items() if k[2] == role] for role in ROLES}
    if not all(grouped.values()):
        return None
    rng = random.Random(222)
    # The same seed is reused across roles and profiles. Resample whole seeds.
    clusters = {}
    for (profile, seed, role), value in deltas.items():
        clusters[seed] = clusters.get(seed, 0) + ROLE_COUNT[role] * value
    cluster_means = [value * len(clusters) / (14 * len(grouped["villager"])) for value in clusters.values()]
    samples = [statistics.mean(rng.choices(cluster_means, k=len(cluster_means))) for _ in range(3000)]
    samples.sort()
    return {"delta": round(sum(ROLE_COUNT[r] * statistics.mean(grouped[r]) for r in ROLES) / 14, 4),
            "bootstrap_95": [round(samples[i], 4) for i in (75, 2924)],
            "role_pairs": {r: {"n": len(v), "positive": sum(x > 0 for x in v),
                               "negative": sum(x < 0 for x in v)} for r, v in grouped.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", choices=tuple(STYLES), default=["balanced", "disciplined"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103, 104])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS[:4]))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model-opponents", action="store_true", help="use up to two model-driven opponents")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("logs/research-model-cache"))
    parser.add_argument("--output", type=Path, default=Path("logs/werewolf-research.json"))
    parser.add_argument("--replay", action="store_true", help="use recorded responses only")
    args = parser.parse_args()
    load_dotenv(args.env_file) if args.env_file else load_dotenv()
    if args.replay:
        os.environ.setdefault("DEEPSEEK_API_KEY", "offline")
        os.environ.setdefault("JEV_API_KEY", "offline")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("DEEPSEEK_API_KEY is required")
    deepseek = deepseek_from_env()
    token = os.environ.get("JEV_API_KEY") or os.environ.get("TYPESAFE_API_KEY")
    if (args.model_opponents or "jev" in args.variants) and not token:
        parser.error("JEV_API_KEY is required for Jev experiments")
    jev = JevMoves(token, deepseek) if token else None
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = [(profile, seed, role, variant) for profile in args.profiles for seed in args.seeds
             for role in ROLES for variant in args.variants]
    rows = []
    with tempfile.TemporaryDirectory(prefix="werewolf-baseline-") as tmp:
        baselines = {k: load_baseline(Path(tmp) / k, corrected=k == "rules_fixed")
                     for k in ("legacy", "rules_fixed") if k in args.variants}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_game, c, baselines, deepseek, jev, args.cache, args.replay, args.model_opponents)
                       for c in cases]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                print(f"{len(rows)}/{len(cases)} {row['profile']} {row['seed']} {row['role']} {row['variant']} "
                      f"points={row['points']} fallbacks={row['fallbacks']}", flush=True)
    rows.sort(key=lambda r: (r["profile"], r["seed"], r["role"], r["variant"]))
    result = {"baseline": BASELINE, "deepseek_model": deepseek.model, "jev_model": jev.model if jev else None,
              "profiles": args.profiles, "seeds": args.seeds, "model_opponents": args.model_opponents,
              "summary": {k: totals([r for r in rows if r["variant"] == k]) for k in args.variants},
              "paired": {k: paired(rows, "full", k) for k in args.variants if k != "full" and "full" in args.variants},
              "games": rows}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"paired": result["paired"], "expected_points":
                      {k: v.get("expected_class_points") for k, v in result["summary"].items()}}, indent=2))


if __name__ == "__main__":
    main()
