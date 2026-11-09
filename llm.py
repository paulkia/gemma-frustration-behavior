"""Minimal async client for OpenAI-compatible chat endpoints, with a spending cap.

Today this talks to OpenRouter. On the rented GPU later, point `base_url` at a
local vLLM server (http://localhost:8000/v1) and the rest of the code is unchanged.
"""

import asyncio
import os
import random

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1"


class BudgetExceeded(RuntimeError):
    pass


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
                 api_key: str | None = None, max_concurrency: int = 16):
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if base_url == OPENROUTER_URL and not key:
            raise RuntimeError("Set OPENROUTER_API_KEY in your environment.")
        self.base_url = base_url
        self.budget = budget
        self.sem = asyncio.Semaphore(max_concurrency)
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(600.0, connect=30.0),
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )

    async def chat(self, model: str, messages: list[dict], temperature: float = 1.0,
                   max_tokens: int = 4096) -> dict:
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

    async def _post_with_retries(self, body: dict, tries: int = 8) -> dict:
        for attempt in range(tries):
            try:
                r = await self.http.post(f"{self.base_url}/chat/completions", json=body)
                if r.status_code == 200:
                    data = r.json()
                    if data.get("choices"):
                        return data
                    err = data.get("error", data)
                elif r.status_code in (408, 429, 500, 502, 503, 504, 520, 524, 529):
                    err = f"HTTP {r.status_code}: {r.text[:300]}"
                else:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:1000]}")
            except (httpx.TransportError, httpx.TimeoutException) as e:
                err = repr(e)
            if attempt == tries - 1:
                raise RuntimeError(f"Request failed after {tries} tries: {err}")
            await asyncio.sleep(min(60, 2 ** attempt) + random.random())

    async def close(self) -> None:
        await self.http.aclose()
