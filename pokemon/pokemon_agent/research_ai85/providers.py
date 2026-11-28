"""Budgeted decisions and usage logging against the providers' official endpoints."""

from datetime import datetime, timezone
from math import isfinite
import os
from pathlib import Path
import subprocess
from time import perf_counter

import httpx


JEV = "jev-1.14.0"
FLASH = "deepseek-flash"
PRO = "deepseek-v4-pro"
ENDPOINTS = {
    JEV: "https://api.typesafe.ai/v1/systemone",
    FLASH: "https://api.deepseek.com/chat/completions",
    PRO: "https://api.deepseek.com/chat/completions",
}
PEAK_RATES = {JEV: (.042, .042, 0.), FLASH: (.006, .30, 1.20), PRO: (.044, 1.32, 3.96)}
KEY_NAMES = {JEV: "TYPESAFE_API_KEY", FLASH: "DEEPSEEK_API_KEY", PRO: "DEEPSEEK_API_KEY"}
PROJECT = Path(__file__).resolve().parents[2]


def credential_files(project, env_file):
    if env_file is not None:
        if not env_file.is_file():
            raise ValueError("The --env-file path must point to a file")
        return [("explicit .env", env_file)]

    locations = [("checkout .env", project / ".env")]
    try:
        common = subprocess.run(
            ["git", "-C", str(project), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return locations
    metadata = Path(common)
    if metadata.is_absolute() and metadata.name == ".git":
        main = metadata.parent / project.name / ".env"
        if main != project / ".env" and (main.parent / "pyproject.toml").is_file():
            locations.append(("main checkout .env", main))
    return locations


def credentials(names, env_file=None, *, project=PROJECT):
    """Resolve only the requested provider keys and return redaction-safe source labels."""
    if not set(names) <= set(KEY_NAMES.values()):
        raise ValueError("Expected Jev or DeepSeek credential names")
    keys = {name: os.environ[name].strip() for name in names if os.environ.get(name, "").strip()}
    sources = dict.fromkeys(keys, "process environment")
    if set(keys) == set(names) and env_file is None:
        return keys, sources
    for source, path in credential_files(project, env_file):
        if not path.is_file():
            continue
        from dotenv import dotenv_values

        values = dotenv_values(path, interpolate=False)
        for name in names:
            value = (values.get(name) or "").strip()
            if name not in keys and value:
                keys[name], sources[name] = value, source
        if set(keys) == set(names):
            break
    return keys, sources


class Service:
    def __init__(self, model, key, limit):
        self.model = model
        self.key = key
        self.limit = limit
        self.records = []
        self.last_error = None
        self.disabled = False
        self.client = httpx.Client(follow_redirects=False, trust_env=False)

    def close(self):
        self.client.close()

    @property
    def available(self):
        return not self.disabled and len(self.records) < self.limit

    def request(self, body, phase, timeout):
        if not self.available or timeout < .5:
            return None
        started = perf_counter()
        record = dict(model_requested=self.model, phase=phase, utc=datetime.now(timezone.utc).isoformat())
        self.records.append(record)
        try:
            response = self.client.post(ENDPOINTS[self.model], json=dict(body, model=self.model), timeout=timeout,
                                        headers={"Authorization": f"Bearer {self.key}"})
            if response.status_code != 200:
                self.last_error = record["outcome"] = f"HTTP {response.status_code}"
                self.disabled = response.status_code in (401, 402, 403, 429)
                return None
            result = response.json()
            usage = result.get("usage") or {}
            record.update(model=result.get("model"), outcome="response")
            if self.model == JEV:
                hit = 0
                miss, output = usage.get("input_tokens"), usage.get("output_tokens")
            else:
                hit = usage.get("prompt_cache_hit_tokens") or 0
                miss = usage.get("prompt_cache_miss_tokens")
                if miss is None and type(usage.get("prompt_tokens")) is int:
                    miss = usage["prompt_tokens"] - hit
                output = usage.get("completion_tokens")
            if type(miss) is int and type(hit) is int and (type(output) is int or self.model == JEV):
                rates = PEAK_RATES[self.model]
                record.update(input_hit=hit, input_miss=miss, output=output,
                              peak_usd=(hit * rates[0] + miss * rates[1] + (output or 0) * rates[2]) / 1e6)
            if perf_counter() - started > timeout:
                self.last_error = record["outcome"] = "late"
                return None
            self.last_error = None
            return result
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            self.last_error = record["outcome"] = type(exc).__name__
            return None
        finally:
            record["seconds"] = round(perf_counter() - started, 4)


def choice(instructions, criteria):
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def probabilities(answer, labels):
    if not isinstance(answer, dict) or not isinstance(answer.get("probabilities"), dict):
        return None
    values = [answer["probabilities"].get(label, 0.) for label in labels]
    if any(type(value) not in (float, int) or not isfinite(value) or not 0 <= value <= 1 for value in values):
        return None
    total = sum(values)
    if not total:
        return None
    return [value / total for value in values]


def select_jev(service, phase, state, questions, timeout):
    result = service.request({"state": state, "questions": questions}, phase, timeout)
    if result is not None and isinstance(result.get("answers"), dict):
        return result["answers"]
    return {}


def select_deepseek(service, phase, state, instruction, timeout, *, think=False):
    import json

    budget = 1024 if think else 240
    body = {
        "max_tokens": budget, "temperature": .2, "response_format": {"type": "json_object"},
        "thinking": {"type": "enabled" if think else "disabled"},
        "messages": [
            {"role": "system", "content": (
                "Act as a Pokémon VGC doubles strategist. No Terastallization. Only use the player-visible state. "
                "Closed-set IDs refer to supplied legal actions. Return JSON only. " + instruction
            )},
            {"role": "user", "content": json.dumps(state, ensure_ascii=True, separators=(",", ":"))},
        ],
    }
    result = service.request(body, phase, timeout)
    if result is not None:
        try:
            parsed = json.loads(result["choices"][0]["message"]["content"] or "null")
            if isinstance(parsed, dict):
                return parsed
        except (IndexError, KeyError, TypeError, ValueError):
            pass
        service.records[-1]["outcome"] = "invalid_reply"
    return {}
