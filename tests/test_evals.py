from evals.generate import heuristic_reject, sample_chunks
from evals.ood_questions import OUT_OF_DOMAIN, UNANSWERABLE
from evals.retrieval_eval import first_rank, retrieval_metrics
from evals.run_eval import CONFIGS, JUDGE_MODEL, aggregate

CHUNK = {"text": "The kubelet uses liveness probes to know when to restart a container. It checks every 10 seconds."}


def item(**kw):
    base = {
        "skip": False,
        "question": "What does the kubelet use liveness probes for in Kubernetes?",
        "answer": "To know when to restart a container.",
        "evidence_quote": "liveness probes to know when to restart a container",
    }
    base.update(kw)
    return base


def test_heuristic_filters():
    assert heuristic_reject(item(), CHUNK) is None
    assert heuristic_reject(item(skip=True), CHUNK) == "generator_skipped"
    assert heuristic_reject(item(question="What is it?"), CHUNK) == "question_length"
    assert heuristic_reject(item(question="What does the passage say about liveness probes and the kubelet?"), CHUNK) \
        == "deictic_wording"
    assert heuristic_reject(item(answer="Restart."), CHUNK) == "answer_too_short"
    assert heuristic_reject(item(evidence_quote="readiness probes decide when traffic is sent to it"), CHUNK) \
        == "evidence_quote_not_in_chunk"
    # whitespace / case / punctuation differences in the quote are tolerated
    assert heuristic_reject(item(evidence_quote="Liveness  probes to know when to RESTART a container."), CHUNK) is None


def test_sampling_is_seeded_one_chunk_per_doc_and_skips_link_lists():
    chunks = []
    for d in range(30):
        for i in range(3):
            chunks.append({"chunk_id": f"doc{d}#{i:03d}", "doc_id": f"doc{d}", "n_words": 120, "section": "Body"})
        chunks.append({"chunk_id": f"doc{d}#003", "doc_id": f"doc{d}", "n_words": 120, "section": "What's next"})
        chunks.append({"chunk_id": f"doc{d}#004", "doc_id": f"doc{d}", "n_words": 20, "section": "Body"})
    a, b = sample_chunks(chunks, 10, seed=1), sample_chunks(chunks, 10, seed=1)
    assert [c["chunk_id"] for c in a] == [c["chunk_id"] for c in b]
    assert len({c["doc_id"] for c in a}) == 10
    assert all(c["section"] == "Body" and c["n_words"] == 120 for c in a)
    assert [c["chunk_id"] for c in a] != [c["chunk_id"] for c in sample_chunks(chunks, 10, seed=2)]


def test_no_answer_sets_are_large_enough_and_unique():
    qs = OUT_OF_DOMAIN + UNANSWERABLE
    assert len(qs) >= 30 and len(set(qs)) == len(qs)


def test_first_rank():
    assert first_rank(["a", "b", "c"], {"c", "z"}) == 3
    assert first_rank(["a"], {"z"}) is None


def test_retrieval_metrics_on_tiny_index(tiny_retriever):
    gold = "tasks/configure-pod-container/configure-liveness-readiness-startup-probes#000"
    questions = [
        {"question": "How does an HTTP liveness probe restart a container?", "gold_chunk_ids": [gold],
         "gold_doc_id": gold.split("#")[0]},
        {"question": "What is a ConfigMap used to store?", "gold_chunk_ids": ["missing#000"], "gold_doc_id": "missing"},
    ]
    m = retrieval_metrics(tiny_retriever, questions, "hybrid")
    assert m["n"] == 2 and m["recall@1"] == 0.5 and m["recall@10"] == 0.5 and m["mrr@10"] == 0.5


def row(**kw):
    base = {
        "type": "in_domain", "decision": "answer", "reason": None, "correctness": "correct", "gold_rank": 1,
        "grounding_verdict": "grounded", "any_cached": False, "total_ms": 1000.0, "latency_ms": 1000.0,
        "prompt_tokens": 100, "completion_tokens": 10, "cost_usd": 0.001,
    }
    base.update(kw)
    return base


def test_aggregate_metrics():
    rows = [
        row(),
        row(correctness="incorrect", latency_ms=3000.0),
        row(decision="refuse", reason="ungrounded", correctness=None, grounding_verdict="ungrounded", gold_rank=None),
        row(decision="not_in_docs", reason="low_retrieval", correctness=None, grounding_verdict=None, gold_rank=7),
        row(type="out_of_domain", decision="refuse", reason="out_of_domain", correctness=None, grounding_verdict=None),
        row(type="unanswerable", decision="answer", correctness=None, any_cached=True),
    ]
    m = aggregate(rows)
    assert m["n_in_domain"] == 4 and m["n_no_answer_expected"] == 2
    assert m["answer_rate_in_domain"] == 0.5 and m["false_refusal_rate"] == 0.5
    assert m["correct_of_answered"] == 0.5 and m["correct_of_all_in_domain"] == 0.25
    assert m["retrieval_recall@5"] == 0.5
    assert m["grounding_rate"] == round(2 / 3, 4)
    assert m["refusal_accuracy_no_answer"] == 0.5
    assert m["refusal_accuracy_out_of_domain"] == 1.0 and m["refusal_accuracy_unanswerable"] == 0.0
    assert m["latency_n"] == 6 and m["latency_ms_p95_all"] == 3000.0
    assert m["decision_reasons"]["refuse:ungrounded"] == 1


def test_aggregate_does_not_count_errors_as_refusals_and_handles_unjudged_rows():
    rows = [
        row(correctness=None),  # answered but never judged (live_eval --no-judge)
        row(decision="refuse", reason="llm_error", correctness=None, grounding_verdict=None, gold_rank=None),
        row(type="out_of_domain", decision="refuse", reason="runner_error", correctness=None, grounding_verdict=None),
        row(type="out_of_domain", decision="answer", reason=None, correctness=None),
    ]
    m = aggregate(rows)
    assert m["answer_rate_in_domain"] == 0.5 and m["false_refusal_rate"] == 0.0 and m["error_rate_in_domain"] == 0.5
    assert m["correct_of_answered"] is None and m["correct_of_all_in_domain"] is None
    assert m["n_no_answer_scored"] == 1 and m["refusal_accuracy_no_answer"] == 0.0
    assert m["latency_n"] == 2


def test_judge_model_is_never_the_generator():
    assert all(cfg["generator_model"] != JUDGE_MODEL for cfg in CONFIGS.values())


def test_live_eval_maps_ask_response_and_retries_rate_limit():
    import json

    import httpx

    from evals.live_eval import run_live

    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        body = json.loads(request.content)
        if "banana" in body["question"]:
            return httpx.Response(200, json={"decision": "refuse", "reason": "out_of_domain", "answer": None,
                                             "citations": [], "retrieval": None, "timings_ms": {"total": 5.0}})
        return httpx.Response(200, json={
            "decision": "answer", "reason": None, "answer": "A Pod is the smallest unit [1].",
            "citations": [{"n": 1, "chunk_id": "concepts/pods#001"}],
            "retrieval": {"hits": [{"chunk_id": "concepts/other#000"}, {"chunk_id": "concepts/pods#001"}]},
            "grounding": {"verdict": "grounded"}, "confidence": 0.9, "timings_ms": {"total": 1234.5},
            "usage": {"prompt_tokens": 900, "completion_tokens": 50}, "cost_estimate": {"usd": 0.0002},
        })

    questions = [
        {"id": "q-1", "type": "in_domain", "question": "What is a Pod?", "reference_answer": "The smallest unit.",
         "gold_chunk_ids": ["concepts/pods#001"]},
        {"id": "q-2", "type": "out_of_domain", "question": "How do I bake banana bread?", "reference_answer": None,
         "gold_chunk_ids": []},
    ]
    slept: list[float] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows = run_live(questions, client, "https://demo.test/", judge=None, delay_s=0.5, sleep=slept.append)
    assert calls["n"] == 3 and slept == [2.0, 0.5]
    assert rows[0]["decision"] == "answer" and rows[0]["gold_rank"] == 2
    assert rows[0]["citations"] == ["concepts/pods#001"]
    assert rows[0]["prompt_tokens"] == 900 and rows[0]["cost_usd"] == 0.0002 and "error" not in rows[0]
    assert rows[1]["decision"] == "refuse" and rows[1]["reason"] == "out_of_domain"
    m = aggregate(rows)
    assert m["answer_rate_in_domain"] == 1.0 and m["refusal_accuracy_no_answer"] == 1.0 and m["runner_errors"] == 0


def test_live_eval_reports_runner_error_when_endpoint_is_down():
    import httpx

    from evals.live_eval import ask_one

    q = {"id": "q-1", "type": "in_domain", "question": "What is a Pod?", "gold_chunk_ids": ["x#000"]}
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
        row = ask_one(client, "https://demo.test", q, max_retries=2, sleep=lambda s: None)
    assert row["reason"] == "runner_error" and row["error"] == "HTTP 500" and row["decision"] == "refuse"
