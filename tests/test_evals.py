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
        "grounding_verdict": "grounded", "any_cached": False, "total_ms": 1000.0,
        "prompt_tokens": 100, "completion_tokens": 10, "cost_usd": 0.001,
    }
    base.update(kw)
    return base


def test_aggregate_metrics():
    rows = [
        row(),
        row(correctness="incorrect", total_ms=3000.0),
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
    assert m["latency_n_uncached"] == 5 and m["latency_ms_p95_all"] == 3000.0
    assert m["decision_reasons"]["refuse:ungrounded"] == 1


def test_judge_model_is_never_the_generator():
    assert all(cfg["generator_model"] != JUDGE_MODEL for cfg in CONFIGS.values())
