"""Optional model for discrete moves. DeepSeek still generates discussion."""

from __future__ import annotations

import json

import httpx

from examples.llm.providers import ProviderError


class JevMoves:
    model = "jev-latest"

    def __init__(self, api_key, discussion_provider, *, transport=None):
        self.discussion_provider = discussion_provider
        self._http = httpx.Client(
            base_url="https://api.typesafe.ai",
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    def complete_structured(self, messages, name, schema, *, timeout=None):
        if name != "choose_action":
            return self.discussion_provider.complete_structured(messages, name, schema, timeout=timeout)
        prompt = json.loads(messages[1]["content"])
        try:
            sub_phase = json.loads(prompt["state"]).get("game_state", {}).get("phase")
        except (AttributeError, TypeError, ValueError):
            sub_phase = None
        criteria = {row["action_id"]: row["label"] or row["action_id"] for row in prompt["legal_actions"]}
        instructions = {
            "day_vote": "Choose the best day vote for your actual team. Consider verified facts, plausible threats and live vote coordination.",
            "night_wolf": "Choose the night elimination that most improves your wolf team's chance of winning.",
            "night_seer": "Choose an unchecked seat whose result would most improve the village's next vote.",
        }.get(sub_phase, "Choose the best legal move for your role and the current sub-phase.")
        body = {
            "model": self.model,
            "state": {"game_record": prompt, "strategy": messages[0]["content"]},
            "questions": {"move": {"type": "choice", "instructions": instructions, "criteria": criteria}},
        }
        try:
            response = self._http.post("/v1/systemone", json=body, timeout=min(timeout or 8, 8))
            if not response.is_success:
                raise ProviderError(f"Jev request failed (HTTP {response.status_code})")
            move = response.json()["answers"]["move"]["choice"]
            if move not in schema["properties"]["action_id"]["enum"]:
                raise ValueError("unlisted move")
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise ProviderError(f"Jev decision failed ({type(exc).__name__})") from None
        return {"action_id": move, "reasoning_summary": "Selected a listed action."}
