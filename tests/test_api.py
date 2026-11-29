from fastapi.testclient import TestClient

from src.api import create_app
from src.ratelimit import RateLimiter


class FakePipeline:
    def __init__(self):
        self.calls = []

    def ask(self, question, retrieval_mode=None):
        self.calls.append((question, retrieval_mode))
        return {"question": question, "decision": "answer", "answer": "ok [1]", "citations": []}


def make_client(**limits):
    pipeline = FakePipeline()
    return TestClient(create_app(pipeline=pipeline, limiter=RateLimiter(**limits))), pipeline


def test_health_reports_configuration():
    client, _ = make_client()
    body = client.get("/health").json()
    assert body["status"] in {"ok", "index_missing"}
    assert {"index", "retrieval_mode", "generator_model", "llm_configured"} <= set(body)
    assert "api_key" not in str(body).lower()


def test_ask_passes_question_and_mode():
    client, pipeline = make_client()
    r = client.post("/ask", json={"question": "  What is a Pod?  ", "mode": "hybrid"})
    assert r.status_code == 200 and r.json()["decision"] == "answer"
    assert pipeline.calls == [("What is a Pod?", "hybrid")]


def test_ask_validates_input():
    client, pipeline = make_client()
    assert client.post("/ask", json={"question": "a"}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422
    assert client.post("/ask", json={"question": "What is a Pod?", "mode": "magic"}).status_code == 422
    assert pipeline.calls == []


def test_per_ip_minute_limit_returns_429_with_retry_after():
    client, pipeline = make_client(per_ip_per_minute=2)
    assert client.post("/ask", json={"question": "What is a Pod?"}).status_code == 200
    assert client.post("/ask", json={"question": "What is a Pod?"}).status_code == 200
    r = client.post("/ask", json={"question": "What is a Pod?"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    assert len(pipeline.calls) == 2


def test_rate_limiter_windows_and_caps():
    now = [1_000_000.0]
    rl = RateLimiter(per_ip_per_minute=2, per_ip_per_day=3, global_per_day=4, clock=lambda: now[0])
    assert rl.check("a")[0] and rl.check("a")[0]
    allowed, reason, retry = rl.check("a")
    assert not allowed and "minute" in reason and 1 <= retry <= 61
    now[0] += 61  # minute window slides
    assert rl.check("a")[0]
    assert rl.check("a")[1] == "daily limit per IP reached"
    assert rl.check("b")[0]  # 4th request overall
    assert rl.check("c")[1] == "global daily cap reached"
    now[0] += 86400  # next day resets daily counters
    assert rl.check("c")[0] and rl.check("a")[0]
