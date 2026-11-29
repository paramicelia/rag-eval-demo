"""Tracing tests: in-memory exporter, no network. Tracing must be off (None) without configuration."""

from __future__ import annotations

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.pipeline import Pipeline, PipelineConfig
from src.tracing import build_tracer

from .test_pipeline import FakeLLM, Q

ENV_VARS = (
    "OTEL_EXPORTER_OTLP_ENDPOINT", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST", "TRACE_CONTENT",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def traced(tiny_retriever, llm):
    exporter = InMemorySpanExporter()
    config = PipelineConfig(
        retrieval_mode="hybrid_rerank", generator_model="openai/gpt-oss-20b",
        judge_model="meta-llama/llama-3.3-70b-instruct", top_k=3,
    )
    return Pipeline(tiny_retriever, llm, config, tracer=build_tracer(span_exporter=exporter)), exporter


def by_name(exporter):
    return {s.name: s for s in exporter.get_finished_spans()}


def test_build_tracer_is_none_without_env():
    assert build_tracer() is None


def test_build_tracer_none_with_partial_langfuse_env(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-placeholder")
    assert build_tracer() is None


def test_answer_spans_and_attributes(tiny_retriever):
    pipe, exporter = traced(tiny_retriever, FakeLLM())
    out = pipe.ask(Q)
    spans = by_name(exporter)
    assert set(spans) == {"rag.ask", "ood", "retrieval", "generation", "grounding"}
    root = spans["rag.ask"]
    assert root.parent is None
    for name in ("ood", "retrieval", "generation", "grounding"):
        assert spans[name].parent.span_id == root.context.span_id
        assert spans[name].context.trace_id == root.context.trace_id
    assert root.attributes["rag.decision"] == "answer" == out["decision"]
    assert root.attributes["rag.confidence"] == 0.9
    assert "rag.reason" not in root.attributes  # None is skipped
    gen = spans["generation"].attributes
    assert gen["llm.model"] == "openai/gpt-oss-20b"
    assert gen["llm.prompt_tokens"] == 100 and gen["llm.completion_tokens"] == 20
    assert gen["llm.cost_usd_est"] >= 0
    ret = spans["retrieval"].attributes
    assert ret["retrieval.mode"] == "hybrid_rerank" and ret["retrieval.n_hits"] >= 1
    assert "retrieval.gate_score" in ret and "retrieval.gate_threshold" in ret


def test_out_of_domain_refusal_spans(tiny_retriever):
    pipe, exporter = traced(tiny_retriever, FakeLLM(ood={"in_domain": False, "reason": "cooking"}))
    pipe.ask("What is the best banana bread recipe?")
    spans = by_name(exporter)
    assert set(spans) == {"rag.ask", "ood"}
    assert spans["ood"].parent.span_id == spans["rag.ask"].context.span_id
    assert spans["rag.ask"].attributes["rag.decision"] == "refuse"
    assert spans["rag.ask"].attributes["rag.reason"] == "out_of_domain"


def test_content_not_traced_by_default_but_opt_in(tiny_retriever, monkeypatch):
    pipe, exporter = traced(tiny_retriever, FakeLLM())
    pipe.ask(Q)
    assert all(Q not in str(s.attributes.values()) for s in exporter.get_finished_spans())
    monkeypatch.setenv("TRACE_CONTENT", "1")
    exporter.clear()
    pipe.ask(Q)
    assert by_name(exporter)["rag.ask"].attributes["rag.question"] == Q


def test_traced_result_matches_untraced(tiny_retriever):
    pipe, _ = traced(tiny_retriever, FakeLLM())
    plain = Pipeline(tiny_retriever, FakeLLM(), pipe.config).ask(Q)
    got = pipe.ask(Q)
    for d in (plain, got):
        d.pop("timings_ms")
        d["retrieval"].pop("hits")
    assert plain == got
