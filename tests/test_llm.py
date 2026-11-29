from __future__ import annotations

import httpx
import pytest

from src import llm as llm_mod
from src.llm import LLMClient, LLMError, estimate_cost_usd, parse_json

SECRET = "sk-test-secret-value"


def ok_body(text: str = '{"a": 1}') -> dict:
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 11, "completion_tokens": 7}}


def client(handler, tmp_path, use_cache=True) -> LLMClient:
    return LLMClient(
        base_url="https://llm.test/v1", api_key=SECRET, cache_dir=tmp_path, use_cache=use_cache,
        transport=httpx.MockTransport(handler),
    )


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)


def test_parse_json_variants():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('<think>hmm {"x": 0}</think>\nSure: {"a": {"b": 2}} done') == {"a": {"b": 2}}
    with pytest.raises(LLMError):
        parse_json("no json here")
    with pytest.raises(LLMError):
        parse_json("[1, 2]")


def test_chat_sends_bearer_and_returns_usage(tmp_path):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["url"] = str(request.url)
        return httpx.Response(200, json=ok_body())

    data, res = client(handler, tmp_path).chat_json("m", "sys", "user", json_mode=True)
    assert data == {"a": 1}
    assert seen["auth"] == f"Bearer {SECRET}" and seen["url"] == "https://llm.test/v1/chat/completions"
    assert (res.prompt_tokens, res.completion_tokens, res.cached) == (11, 7, False)


def test_retries_on_429_then_succeeds(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, json={"error": "slow down"})
        return httpx.Response(200, json=ok_body())

    res = client(handler, tmp_path).chat("m", "s", "u")
    assert calls["n"] == 3 and res.text == '{"a": 1}'


def test_disk_cache_avoids_second_request(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json=ok_body())

    c = client(handler, tmp_path)
    first = c.chat("m", "s", "u")
    second = c.chat("m", "s", "u")
    assert calls["n"] == 1 and first.cached is False and second.cached is True
    assert second.text == first.text and second.prompt_tokens == 11
    c.chat("m", "s", "different question")
    assert calls["n"] == 2


def test_non_retryable_error_does_not_leak_the_key(tmp_path):
    def handler(request):
        return httpx.Response(401, json={"error": f"bad key {SECRET}"})

    with pytest.raises(LLMError) as e:
        client(handler, tmp_path).chat("m", "s", "u")
    assert "401" in str(e.value) and SECRET not in str(e.value)


def test_gives_up_after_max_retries_and_on_empty_completion(tmp_path):
    with pytest.raises(LLMError) as e:
        client(lambda r: httpx.Response(503), tmp_path).chat("m", "s", "u")
    assert "503" in str(e.value)
    with pytest.raises(LLMError) as e:
        client(lambda r: httpx.Response(200, json=ok_body("  ")), tmp_path).chat("m", "s", "u2")
    assert "empty completion" in str(e.value)


def test_missing_key_fails_fast(tmp_path):
    c = LLMClient(base_url="https://llm.test/v1", api_key="", cache_dir=tmp_path)
    with pytest.raises(LLMError):
        c.chat("m", "s", "u")


def test_cost_estimate_uses_list_price():
    assert estimate_cost_usd("openai/gpt-oss-120b", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert estimate_cost_usd("unknown/model", 1_000_000, 0) == pytest.approx(0.50)
