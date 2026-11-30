"""Minimal async client for OpenAI-compatible chat endpoints, with a spending cap.

Today this talks to OpenRouter. On the rented GPU later, point `base_url` at a
local vLLM server (http://localhost:8000/v1) and the rest of the code is unchanged.
"""

import asyncio
import json
import os
import random
import re

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1"

# Every OpenRouter call goes to one provider, so serving can't vary between calls or arms.
# All of them serve Gemma 3 27B in fp8. In the smoke2 runs Parasail returned 9 empty replies
# in 313 calls, Nebius none in 288.
DEFAULT_PROVIDER = "nebius"

DEFAULT_MAX_CONCURRENCY = 16
DEFAULT_MAX_TOKENS = 4096
REQUEST_TIMEOUT_S = 600.0   # long generations can take minutes
CONNECT_TIMEOUT_S = 30.0

MAX_TRIES = 8
MAX_BACKOFF_S = 60          # cap on exponential backoff between retries
# Timeouts, rate limits, and server/gateway errors (incl. Cloudflare 520/524, overloaded 529).
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 520, 524, 529})
RETRY_ERROR_CHARS = 300     # response body kept in a retryable error message
FATAL_ERROR_CHARS = 1000    # response body kept in a non-retryable error message


class BudgetExceeded(RuntimeError):
    pass

class ContextWindowExceeded(RuntimeError):
    pass


# Error codes/messages for prompt+output exceeding the model's context. Wording varies by
# provider (OpenAI-style, OpenRouter, vLLM), so match several known forms. Matched only
# against the server's error fields, never the model's reply, so bad model output can't
# be mistaken for a context error.
CONTEXT_ERROR_CODES = frozenset({"context_length_exceeded"})
CONTEXT_ERROR_RE = re.compile(
    r"context[_ ](length|window)|maximum context|"
    r"max_(completion_)?tokens[^.]*(exceed|too large|greater than)",
    re.IGNORECASE,
)


def is_context_error(status: int, body: str) -> bool:
    if status != 400:
        return False
    try:
        err = json.loads(body).get("error")
    except (ValueError, AttributeError):
        err = None
    if isinstance(err, dict):
        if err.get("code") in CONTEXT_ERROR_CODES:
            return True
        text = str(err.get("message") or "")
    else:
        text = str(err or "")
    return bool(CONTEXT_ERROR_RE.search(text))


class Budget:
    """Tracks dollars spent across all calls; refuses new calls once over the cap."""

    def __init__(self, cap_usd: float):
        self.cap = cap_usd
        self.spent = 0.0

    def check(self) -> None:
        if self.spent >= self.cap:
            raise BudgetExceeded(f"Spent ${self.spent:.2f} >= cap ${self.cap:.2f}")

    def add(self, cost: float | None) -> None:
        self.spent += cost or 0.0


class ChatClient:
    def __init__(self, budget: Budget, base_url: str = OPENROUTER_URL,
                 api_key: str | None = None, max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
                 provider: str | None = None):
        """`provider` pins every call to one OpenRouter provider (no fallback to others), so
        quantisation and chat-template handling can't vary between calls."""
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if base_url == OPENROUTER_URL and not key:
            raise RuntimeError("Set OPENROUTER_API_KEY in your environment.")
        if provider and base_url != OPENROUTER_URL:
            raise ValueError("provider pinning only applies to OpenRouter")
        self.base_url = base_url
        self.provider = provider
        self.budget = budget
        self.sem = asyncio.Semaphore(max_concurrency)
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=CONNECT_TIMEOUT_S),
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )

    async def chat(self, model: str, messages: list[dict], temperature: float = 1.0,
                   max_tokens: int = DEFAULT_MAX_TOKENS) -> dict:
        """One chat completion. Returns text, finish reason, provider, token usage, and $ cost."""
        # Checked before the call, so concurrent calls can overshoot the cap slightly.
        self.budget.check()
        body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.base_url == OPENROUTER_URL:
            body["usage"] = {"include": True}  # makes OpenRouter report the $ cost
        if self.provider:
            body["provider"] = {"order": [self.provider], "allow_fallbacks": False}
        async with self.sem:
            data = await self._post_with_retries(body)
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        cost = usage.get("cost")
        self.budget.add(cost)
        return {
            "text": choice["message"].get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "provider": data.get("provider"),
            "usage": {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")},
            "cost": cost,
        }

    async def _post_with_retries(self, body: dict, tries: int = MAX_TRIES) -> dict:
        """POST with exponential backoff on transient failures; raises on anything else."""
        for attempt in range(tries):
            try:
                r = await self.http.post(f"{self.base_url}/chat/completions", json=body)
                if r.status_code == 200:
                    data = r.json()
                    if data.get("choices"):
                        return data
                    err = data.get("error", data)
                elif r.status_code in RETRYABLE_STATUS_CODES:
                    err = f"HTTP {r.status_code}: {r.text[:RETRY_ERROR_CHARS]}"
                elif is_context_error(r.status_code, r.text):
                    raise ContextWindowExceeded(f"HTTP {r.status_code}: {r.text[:FATAL_ERROR_CHARS]}")
                else:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:FATAL_ERROR_CHARS]}")
            except (httpx.TransportError, httpx.TimeoutException) as e:
                err = repr(e)
            if attempt == tries - 1:
                raise RuntimeError(f"Request failed after {tries} tries: {err}")
            await asyncio.sleep(min(MAX_BACKOFF_S, 2 ** attempt) + random.random())  # + jitter

    async def close(self) -> None:
        await self.http.aclose()
