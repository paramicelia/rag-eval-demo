"""Pipeline tests with a scripted fake LLM and the tiny hashing-embedder index."""

from __future__ import annotations

import pytest

from src.llm import LLMError, LLMResult
from src.pipeline import GEN_SYSTEM, GROUNDING_SYSTEM, OOD_SYSTEM, Pipeline, PipelineConfig, format_context

Q = "How does an HTTP liveness probe restart a container?"


class FakeLLM:
    """Returns a canned JSON object per layer (keyed by system prompt) and records every call."""

    def __init__(self, ood=None, gen=None, grounding=None, fail_on=None):
        self.responses = {
            OOD_SYSTEM: ood if ood is not None else {"in_domain": True},
            GEN_SYSTEM: gen if gen is not None else {
                "answerable": True, "answer": "The kubelet restarts the container when the probe fails [1].",
                "citations": [1], "confidence": 0.9,
            },
            GROUNDING_SYSTEM: grounding if grounding is not None else {"verdict": "grounded", "unsupported_claims": []},
        }
        self.fail_on = fail_on
        self.calls: list[tuple[str, str, str]] = []

    def chat_json(self, model, system, user, **kw):
        self.calls.append((model, system, user))
        if self.fail_on == system:
            raise LLMError("LLM request failed: HTTP 500")
        return self.responses[system], LLMResult(text="{}", model=model, prompt_tokens=100, completion_tokens=20)


def make(tiny_retriever, llm, **cfg):
    config = PipelineConfig(
        retrieval_mode=cfg.pop("retrieval_mode", "hybrid_rerank"),
        generator_model="openai/gpt-oss-20b",
        judge_model="meta-llama/llama-3.3-70b-instruct",
        top_k=3,
        **cfg,
    )
    return Pipeline(tiny_retriever, llm, config)


def test_answer_path_returns_citations_timings_usage_and_cost(tiny_retriever):
    llm = FakeLLM()
    out = make(tiny_retriever, llm).ask(Q)
    assert out["decision"] == "answer" and out["reason"] is None
    assert out["answer"].endswith("[1].")
    assert out["citations"][0]["n"] == 1
    assert out["citations"][0]["url"].startswith("https://kubernetes.io/docs/")
    assert out["citations"][0]["chunk_id"] == out["retrieval"]["hits"][0]["chunk_id"]
    assert {"ood", "retrieval", "generation", "grounding", "total"} <= set(out["timings_ms"])
    assert out["usage"]["prompt_tokens"] == 300 and out["usage"]["completion_tokens"] == 60
    assert set(out["usage"]["by_layer"]) == {"ood", "generation", "grounding"}
    assert out["cost_estimate"]["usd"] > 0 and "list price" in out["cost_estimate"]["label"]
    assert "text" not in out["retrieval"]["hits"][0]


def test_judge_model_differs_from_generator(tiny_retriever):
    llm = FakeLLM()
    make(tiny_retriever, llm).ask(Q)
    models = {system: model for model, system, _ in llm.calls}
    assert models[GEN_SYSTEM] != models[GROUNDING_SYSTEM]


def test_out_of_domain_is_refused_before_retrieval(tiny_retriever):
    llm = FakeLLM(ood={"in_domain": False, "reason": "cooking"})
    out = make(tiny_retriever, llm).ask("What is the best banana bread recipe?")
    assert (out["decision"], out["reason"]) == ("refuse", "out_of_domain")
    assert out["retrieval"] is None and out["answer"] is None
    assert len(llm.calls) == 1


def test_low_retrieval_score_returns_not_in_docs_without_generation(tiny_retriever):
    llm = FakeLLM()
    out = make(tiny_retriever, llm, retrieval_mode="bm25").ask("zzzqqq xyzzy")
    assert (out["decision"], out["reason"]) == ("not_in_docs", "low_retrieval")
    assert all(system != GEN_SYSTEM for _, system, _ in llm.calls)


def test_model_abstention_returns_not_in_docs(tiny_retriever):
    llm = FakeLLM(gen={"answerable": False, "answer": "", "citations": [], "confidence": 0.1})
    out = make(tiny_retriever, llm).ask(Q)
    assert (out["decision"], out["reason"]) == ("not_in_docs", "model_abstained")


@pytest.mark.parametrize("verdict", ["ungrounded", "partially_grounded", ""])
def test_ungrounded_answer_is_withheld(tiny_retriever, verdict):
    llm = FakeLLM(grounding={"verdict": verdict, "unsupported_claims": ["x"]})
    out = make(tiny_retriever, llm).ask(Q)
    assert (out["decision"], out["reason"]) == ("refuse", "ungrounded")
    assert out["answer"] is None


def test_low_confidence_or_missing_citations_are_refused(tiny_retriever):
    low = FakeLLM(gen={"answerable": True, "answer": "Maybe [1].", "citations": [1], "confidence": 0.2})
    assert make(tiny_retriever, low).ask(Q)["reason"] == "low_confidence"
    nocite = FakeLLM(gen={"answerable": True, "answer": "No citation here.", "citations": [], "confidence": 0.9})
    assert make(tiny_retriever, nocite).ask(Q)["reason"] == "low_confidence"
    bogus = FakeLLM(gen={"answerable": True, "answer": "Out of range [9].", "citations": [9], "confidence": 0.9})
    assert make(tiny_retriever, bogus).ask(Q)["reason"] == "low_confidence"


def test_llm_failure_is_reported_not_raised(tiny_retriever):
    out = make(tiny_retriever, FakeLLM(fail_on=GEN_SYSTEM)).ask(Q)
    assert (out["decision"], out["reason"]) == ("refuse", "llm_error")
    assert "HTTP 500" in out["error"] and "total" in out["timings_ms"]


def test_layers_can_be_disabled(tiny_retriever):
    llm = FakeLLM()
    out = make(tiny_retriever, llm, check_ood=False, check_grounding=False).ask(Q)
    assert out["decision"] == "answer"
    assert [system for _, system, _ in llm.calls] == [GEN_SYSTEM]


def test_format_context_numbers_passages(tiny_retriever):
    hits = tiny_retriever.search(Q, mode="hybrid", k=2).hits
    ctx = format_context(hits, max_words=5)
    assert ctx.startswith("[1] ") and "\n\n[2] " in ctx
