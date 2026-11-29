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
    assert estimate_cost_usd("openai/gpt-oss-120b", 1_000_000, 1_000_000) == pytest.approx(0.35 + 0.75)
    assert estimate_cost_usd("unknown/model", 1_000_000, 0) == pytest.approx(0.50)


def test_unparseable_completion_is_evicted_and_retried_once(tmp_path):
    bodies = ["sorry, no json", '{"a": 2}']
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json=ok_body(bodies[min(calls["n"], len(bodies)) - 1]))

    c = client(handler, tmp_path)
    obj, res = c.chat_json("m", "s", "u", json_mode=True)
    assert obj == {"a": 2} and calls["n"] == 2 and not res.cached
    # the good completion replaced the bad one in the cache
    obj, res = c.chat_json("m", "s", "u", json_mode=True)
    assert obj == {"a": 2} and calls["n"] == 2 and res.cached


def test_unparseable_twice_raises_and_leaves_no_cache_entry(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json=ok_body("still not json"))

    c = client(handler, tmp_path)
    with pytest.raises(LLMError):
        c.chat_json("m", "s", "u")
    assert calls["n"] == 2
    assert not list(tmp_path.rglob("*.json"))
    with pytest.raises(LLMError):  # nothing sticky: the next run asks the model again
        c.chat_json("m", "s", "u")
    assert calls["n"] == 4


def test_stale_unparseable_cache_entry_is_replaced(tmp_path):
    c = client(lambda r: httpx.Response(200, json=ok_body("garbage")), tmp_path)
    c.chat("m", "s", "u")  # plain chat caches any non-empty text
    assert len(list(tmp_path.rglob("*.json"))) == 1
    c2 = client(lambda r: httpx.Response(200, json=ok_body('{"ok": true}')), tmp_path)
    obj, _ = c2.chat_json("m", "s", "u")
    assert obj == {"ok": True}
