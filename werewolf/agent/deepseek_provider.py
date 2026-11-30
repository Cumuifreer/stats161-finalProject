"""DeepSeek 版的 provider。

DeepSeek 的 API 跟 OpenAI 差不多，但不支援 json_schema，只有 json_object，
所以把 schema 直接寫進 prompt，回來的答案再交給 LLMAgent 檢查。
.env 要有 DEEPSEEK_API_KEY，模型用 DEEPSEEK_MODEL (預設 deepseek-flash)。
"""

import json
import os
from time import monotonic

import httpx

from examples.llm.providers import OpenAIProvider, ProviderError


class DeepSeekProvider(OpenAIProvider):
    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        hint = ("\n\nReply with only a JSON object that matches this schema:\n"
                + json.dumps(schema))
        messages = [{**messages[0], "content": messages[0]["content"] + hint}, *messages[1:]]
        request = {"model": self.model, "messages": messages,
                "response_format": {"type": "json_object"}, "max_tokens": 400}
        if self.model != "deepseek-reasoner":
            request["thinking"] = {"type": "disabled"}
            request["temperature"] = 0.0
        extra = {"timeout": timeout} if timeout is not None else {}
        started = monotonic()
        reply, body, error, response_text = None, {}, None, None
        try:
            try:
                reply = self._http.post("/chat/completions", json=request, **extra)
            except httpx.HTTPError as exc:
                raise ProviderError(f"DeepSeek request failed ({type(exc).__name__})") from None
            if reply.status_code != 200:
                raise ProviderError(f"DeepSeek request failed (HTTP {reply.status_code})")
            try:
                body = reply.json()
                response_text = body["choices"][0]["message"]["content"]
                data = json.loads(response_text or "")
            except (ValueError, KeyError, IndexError, TypeError):
                raise ProviderError("DeepSeek reply was not valid JSON") from None
            if not isinstance(data, dict):
                raise ProviderError("DeepSeek reply was not a JSON object")
            return data
        except ProviderError as exc:
            error = str(exc)
            raise
        finally:
            self.on_usage(schema_name, monotonic() - started, reply.status_code if reply is not None else None,
                          body if isinstance(body, dict) else {}, error)
            self.on_exchange(schema_name, request, response_text if isinstance(response_text, str) else None, error)

    def on_exchange(self, operation, request, response_text, error):
        """Optional local audit of the request body and returned decision text."""

    def on_usage(self, operation, elapsed, status, response, error):
        """Optional accounting hook. The default provider discards usage."""


def deepseek_from_env():
    return DeepSeekProvider(
        os.environ["DEEPSEEK_API_KEY"],
        os.environ.get("DEEPSEEK_MODEL") or "deepseek-flash",
        base_url=os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
    )
