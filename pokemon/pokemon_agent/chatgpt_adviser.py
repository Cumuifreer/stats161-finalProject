"""Responses transport for the existing closed-set Battle adviser."""

import asyncio
from datetime import datetime, timezone
import json
from time import perf_counter

import httpx

from .chatgpt_oauth import DEFAULT_EFFORT, MODEL, RESOURCE, Session
from .research_ai85.providers import Service


ENDPOINT = RESOURCE + "/responses"


class ChatGPTAdviser(Service):
    def __init__(self, limit, *, effort=DEFAULT_EFFORT, session=None, transport=None):
        super().__init__(MODEL, None, limit)
        self.effort = effort
        self.session = session if session is not None else Session()
        self.runner = asyncio.Runner()
        self.responses = httpx.AsyncClient(follow_redirects=False, trust_env=False, transport=transport)

    def close(self):
        self.runner.run(self.responses.aclose())
        self.runner.close()
        super().close()

    async def _respond(self, token, body, timeout, record):
        async with asyncio.timeout(timeout):
            async with self.responses.stream("POST", ENDPOINT, json=body,
                                             headers={"Authorization": f"Bearer {token}"}) as stream:
                if stream.status_code != 200:
                    record["outcome"] = f"HTTP {stream.status_code}"
                    self.disabled = stream.status_code in (401, 402, 403, 429)
                    return None
                async for line in stream.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].lstrip()
                    if data == "[DONE]":
                        continue
                    event = json.loads(data)
                    if event.get("type") == "response.completed":
                        return event["response"]
                    if event.get("type") in ("error", "response.failed", "response.incomplete"):
                        record["outcome"] = event["type"]
                        return None
                record["outcome"] = "incomplete_stream"
        return None

    def request(self, body, phase, timeout):
        if not self.available or timeout < .5:
            return None
        started = perf_counter()
        record = dict(model_requested=self.model, phase=phase, utc=datetime.now(timezone.utc).isoformat(),
                      billing="chatgpt_plan", effort=self.effort, timeout_s=timeout)
        self.records.append(record)
        try:
            system, user = body["messages"]
            request_body = dict(model=self.model, instructions=system["content"], input=[user], store=False,
                                stream=True, reasoning={"effort": self.effort},
                                text={"format": {"type": "json_schema", "name": "pokemon_action", "strict": True,
                                                 "schema": {"type": "object", "additionalProperties": False,
                                                            "properties": {"id": {"type": "string"},
                                                                           "plan": {"type": "string"}},
                                                            "required": ["id", "plan"]}}})
            try:
                token = self.session.access_token(self.client, timeout)
            except TimeoutError:
                raise
            except (OSError, ValueError, KeyError):
                self.disabled = True
                record["outcome"] = "oauth_unavailable"
                return None
            remaining = timeout - (perf_counter() - started)
            if remaining <= 0:
                raise TimeoutError
            result = self.runner.run(self._respond(token, request_body, remaining, record))
            if result is None:
                return None
            output = "".join(part["text"] for message in result.get("output", ()) if message.get("type") == "message"
                             for part in message.get("content", ()) if part.get("type") == "output_text")
            usage = result.get("usage") or {}
            hit = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
            input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
            if all(type(count) is int for count in (hit, input_tokens, output_tokens)):
                record.update(input_hit=hit, input_miss=input_tokens - hit, output=output_tokens)
            record.update(model=result.get("model"), outcome="response")
            answer = {"model": result.get("model"), "choices": [{"message": {"content": output}}]}
            return answer
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError) as error:
            record["outcome"] = type(error).__name__
            return None
        finally:
            record["seconds"] = round(perf_counter() - started, 4)
