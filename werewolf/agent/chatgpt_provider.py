"""Structured Werewolf decisions using the signed-in user's ChatGPT plan."""

import asyncio
import json
from time import monotonic

import httpx

from examples.llm.providers import ProviderError

from .chatgpt_oauth import LOGIN, MODEL, RESOURCE, Session


class ChatGPTProvider:
    model = MODEL

    def __init__(self, *, session=None, transport=None):
        self.session = session if session is not None else Session()
        self.transport = transport

    def _token(self, client, timeout):
        try:
            return self.session.access_token(client, timeout)
        except (ValueError, OSError, KeyError, TypeError) as error:
            if isinstance(error, TimeoutError):
                raise
            raise ProviderError(f"ChatGPT plan authorization unavailable. Run {LOGIN}.") from None

    def model_available(self, timeout=8.0):
        deadline = monotonic() + timeout
        with httpx.Client(trust_env=False, transport=self.transport) as client:
            token = self._token(client, timeout)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("ChatGPT model discovery timed out")
            response = client.get(f"{RESOURCE}/models", headers={"Authorization": f"Bearer {token}"},
                                  timeout=remaining)
            if response.status_code != 200:
                raise ProviderError(f"ChatGPT model discovery HTTP {response.status_code}")
            body = response.json()
        models = body.get("models", body.get("data")) if isinstance(body, dict) else None
        if not isinstance(models, list):
            raise ProviderError("ChatGPT returned an invalid model catalog.")
        return any(isinstance(row, dict) and row.get("slug", row.get("id")) == self.model for row in models)

    async def _request(self, token, body, timeout):
        async with asyncio.timeout(timeout):
            async with httpx.AsyncClient(trust_env=False, transport=self.transport) as client:
                async with client.stream("POST", f"{RESOURCE}/responses", json=body,
                                         headers={"Authorization": f"Bearer {token}"}) as stream:
                    if stream.status_code != 200:
                        return stream.status_code, None
                    async for line in stream.aiter_lines():
                        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                            continue
                        event = json.loads(line[5:])
                        if event.get("type") == "response.completed":
                            return stream.status_code, event["response"]
                        if event.get("type") in {"error", "response.failed", "response.incomplete"}:
                            raise ProviderError("ChatGPT response did not complete.")
        raise ProviderError("ChatGPT response stream ended before completion.")

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        started = monotonic()
        timeout = 12.0 if timeout is None else timeout
        status, result, response_text, error = None, {}, None, None
        request = {
            "model": self.model,
            "instructions": messages[0]["content"],
            "input": messages[1:],
            "store": False,
            "stream": True,
            "reasoning": {"effort": "medium"},
            "max_output_tokens": 512,
            "text": {"format": {"type": "json_schema", "name": schema_name, "strict": True, "schema": schema}},
        }
        try:
            with httpx.Client(trust_env=False, transport=self.transport) as client:
                token = self._token(client, timeout)
            remaining = timeout - (monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("ChatGPT authorization timed out")
            status, response = asyncio.run(self._request(token, request, remaining))
            if status != 200:
                raise ProviderError(f"ChatGPT plan request failed (HTTP {status}).")
            if not isinstance(response, dict):
                raise ProviderError("ChatGPT returned an invalid response.")
            result = response
            response_text = "".join(part["text"] for message in result.get("output", ())
                                    if message.get("type") == "message"
                                    for part in message.get("content", ()) if part.get("type") == "output_text")
            answer = json.loads(response_text)
            if not isinstance(answer, dict):
                raise ProviderError("ChatGPT reply was not a JSON object.")
            return answer
        except ProviderError as exc:
            error = str(exc)
            raise
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            error = f"ChatGPT response could not be read ({type(exc).__name__})."
            raise ProviderError(error) from None
        finally:
            self.on_usage(schema_name, monotonic() - started, status, result, error)
            self.on_exchange(schema_name, request, response_text, error)

    def on_usage(self, operation, elapsed, status, response, error):
        """Optional local accounting hook."""

    def on_exchange(self, operation, request, response_text, error):
        """Optional local audit hook. Requests never include the OAuth token."""
