"""Minimal OpenAI-compatible chat client: retries with backoff, on-disk cache, token usage, cost estimate.

The API key is only ever sent in the Authorization header; it is never logged or put in errors.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import DEFAULT_PRICE_PER_1M, LIST_PRICE_PER_1M, settings

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False

    @property
    def cost_usd(self) -> float:
        return estimate_cost_usd(self.model, self.prompt_tokens, self.completion_tokens)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimated at list price (see config.LIST_PRICE_PER_1M); the demo runs on a flat subscription."""
    p_in, p_out = LIST_PRICE_PER_1M.get(model, DEFAULT_PRICE_PER_1M)
    return (prompt_tokens * p_in + completion_tokens * p_out) / 1_000_000


def parse_json(text: str) -> dict[str, Any]:
    """Tolerant JSON extraction: strips <think> blocks and code fences, takes the outermost object."""
    cleaned = _FENCE.sub("", _THINK.sub("", text or "")).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start:end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raise LLMError("model did not return a JSON object")


class LLMClient:
    """Chat-completions client. `chat()` returns text + usage; `chat_json()` also parses JSON."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        use_cache: bool | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self._api_key = api_key if api_key is not None else settings.llm_api_key
        self.cache_dir = Path(cache_dir or settings.cache_dir / "llm")
        self.use_cache = settings.llm_cache if use_cache is None else use_cache
        self._client = httpx.Client(timeout=settings.llm_timeout_s, transport=transport)

    def _cache_path(self, payload: dict) -> Path:
        key = hashlib.sha256(json.dumps([self.base_url, payload], sort_keys=True).encode()).hexdigest()
        return self.cache_dir / key[:2] / f"{key}.json"

    @staticmethod
    def _payload(model: str, system: str, user: str, temperature: float = 0.0, max_tokens: int = 800,
                 json_mode: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def chat(
        self,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 800,
        json_mode: bool = False,
        fresh: bool = False,
    ) -> LLMResult:
        """`fresh=True` skips the cache read (the new completion still overwrites the cache entry)."""
        payload = self._payload(model, system, user, temperature, max_tokens, json_mode)

        path = self._cache_path(payload)
        if self.use_cache and not fresh and path.exists():
            d = json.loads(path.read_text())
            return LLMResult(d["text"], model, d["prompt_tokens"], d["completion_tokens"], d["latency_ms"], True)
        if not self._api_key:
            raise LLMError("LLM_API_KEY is not set")

        last = "no attempt made"
        for attempt in range(settings.llm_max_retries):
            t0 = time.perf_counter()
            try:
                r = self._client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                )
            except httpx.HTTPError as e:
                last = f"network error: {type(e).__name__}"
            else:
                if r.status_code == 200:
                    data = r.json()
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    text = msg.get("content") or ""
                    if text.strip():
                        usage = data.get("usage") or {}
                        res = LLMResult(
                            text=text,
                            model=model,
                            prompt_tokens=int(usage.get("prompt_tokens") or 0),
                            completion_tokens=int(usage.get("completion_tokens") or 0),
                            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                        )
                        if self.use_cache:
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_text(json.dumps({
                                "text": res.text, "prompt_tokens": res.prompt_tokens,
                                "completion_tokens": res.completion_tokens, "latency_ms": res.latency_ms,
                            }))
                        return res
                    last = "empty completion"
                elif r.status_code in RETRY_STATUS:
                    last = f"HTTP {r.status_code}"
                else:
                    raise LLMError(f"LLM request failed: HTTP {r.status_code}")
            time.sleep(min(30.0, (2 ** attempt) + random.random()))
        raise LLMError(f"LLM request failed after {settings.llm_max_retries} attempts ({last})")

    def chat_json(self, model: str, system: str, user: str, **kw) -> tuple[dict[str, Any], LLMResult]:
        """Chat + JSON parsing. An unparseable completion is never left in the cache: it is evicted and
        the call is retried once without the cache, so a bad response cannot be replayed on re-runs."""
        res = self.chat(model, system, user, **kw)
        try:
            return parse_json(res.text), res
        except LLMError:
            self._evict(model, system, user, **kw)
        res = self.chat(model, system, user, fresh=True, **kw)
        try:
            return parse_json(res.text), res
        except LLMError:
            self._evict(model, system, user, **kw)
            raise

    def _evict(self, model: str, system: str, user: str, **kw) -> None:
        kw.pop("fresh", None)
        self._cache_path(self._payload(model, system, user, **kw)).unlink(missing_ok=True)
