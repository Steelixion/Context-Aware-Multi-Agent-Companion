"""Client for a local llama.cpp server (OpenAI-compatible /v1/chat/completions)."""
from __future__ import annotations

import json
import time
from typing import AsyncIterator

import httpx


class LLMUnavailable(Exception):
    pass


class LLMClient:
    def __init__(self, base_url: str, model: str = "local", extra: dict | None = None):
        self.base, self.model = base_url.rstrip("/"), model
        self.extra = dict(extra or {})            # added to every request ([llm] request_extra)
        self.last_stats: dict | None = None       # the last reply's first-token time and token rate
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=2.0))

    async def available(self) -> bool:
        try:
            r = await self.http.get(self.base + "/models", timeout=2.0)
            return r.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    async def stream(self, messages: list[dict], max_tokens: int = 160,
                     temperature: float = 0.4, json_schema: dict | None = None) -> AsyncIterator[str]:
        """Stream the reply's tokens. json_schema constrains the output (llama.cpp grammar /
        OpenAI-style structured output); the tokens are still streamed as generated.
        A reply with no text at all raises LLMUnavailable: silence must never pass as an answer."""
        body = dict(model=self.model, messages=messages, max_tokens=max_tokens,
                    temperature=temperature, stream=True, **self.extra)
        if json_schema is not None:
            body["response_format"] = dict(type="json_schema",
                                           json_schema=dict(name="reply", strict=True, schema=json_schema))
        sent = time.monotonic()
        try:
            async with self.http.stream("POST", self.base + "/chat/completions", json=body) as r:
                if r.status_code != 200:
                    raise LLMUnavailable(f"HTTP {r.status_code}")
                got, hidden, finish = False, 0, None
                tokens, first = 0, 0.0
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        choice = json.loads(data)["choices"][0]
                        finish = choice.get("finish_reason") or finish
                        hidden += len(choice["delta"].get("reasoning_content") or "")
                        delta = choice["delta"].get("content")
                    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                        continue   # malformed line, or a usage-only chunk with "choices": []
                    if delta:
                        now = time.monotonic()
                        if not got:
                            got, first = True, now
                        tokens += 1
                        self.last_stats = dict(ttft_s=round(first - sent, 3), tokens=tokens,
                                               tok_s=round((tokens - 1) / (now - first), 1) if now > first else None)
                        yield delta
                if not got:
                    why = f"empty reply (finish_reason={finish}, {hidden} characters of hidden reasoning)"
                    print(f"[llm] {why}", flush=True)
                    raise LLMUnavailable(why)
        except httpx.HTTPError as e:
            raise LLMUnavailable(str(e)) from e

    async def complete(self, messages: list[dict], max_tokens: int = 300,
                       temperature: float = 0.1) -> str:
        return "".join([t async for t in self.stream(messages, max_tokens, temperature)])

    async def close(self) -> None:
        await self.http.aclose()
