import pytest

from src.config import RETRIEVAL_MODES
from src.retriever import rrf_fuse


def test_rrf_fuse_math():
    scores = rrf_fuse([[1, 2, 3], [2, 1]], k=60)
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[3] == pytest.approx(1 / 63)
    assert rrf_fuse([[], []]) == {}


@pytest.mark.parametrize("mode", RETRIEVAL_MODES)
def test_every_mode_finds_the_obvious_chunk(tiny_retriever, mode):
    res = tiny_retriever.search("How does an HTTP liveness probe restart a container?", mode=mode, k=3)
    assert res.mode == mode
    assert res.hits and len(res.hits) <= 3
    assert res.hits[0].doc_id.endswith("configure-liveness-readiness-startup-probes")
    assert res.hits[0].url.startswith("https://kubernetes.io/docs/")
    scores = [h.score for h in res.hits]
    assert scores == sorted(scores, reverse=True)


def test_mode_specific_scores_are_populated(tiny_retriever):
    q = "What is a ConfigMap used to store?"
    dense = tiny_retriever.search(q, mode="dense", k=2).hits[0]
    assert dense.dense_score is not None and dense.bm25_score is None and dense.rerank_score is None
    bm25 = tiny_retriever.search(q, mode="bm25", k=2).hits[0]
    assert bm25.bm25_score is not None and bm25.dense_score is None
    rr = tiny_retriever.search(q, mode="hybrid_rerank", k=2)
    assert rr.hits[0].rerank_score is not None and rr.hits[0].rrf_score is not None
    assert 0.0 <= rr.gate_score <= 1.0 and "rerank" in rr.timings_ms


def test_bm25_with_no_known_tokens_returns_nothing_and_fails_gate(tiny_retriever):
    res = tiny_retriever.search("zzzqqq xyzzy", mode="bm25", k=3)
    assert res.hits == [] and res.passed_gate is False


def test_k_larger_than_corpus_is_clamped(tiny_retriever):
    for mode in RETRIEVAL_MODES:
        res = tiny_retriever.search("pods and services", mode=mode, k=50)
        assert 0 < len(res.hits) <= len(tiny_retriever.chunks)


def test_gate_uses_rerank_probability(tiny_retriever):
    good = tiny_retriever.search("declarative updates for Pods and ReplicaSets Deployment", mode="hybrid_rerank")
    bad = tiny_retriever.search("banana bread recipe oven", mode="hybrid_rerank")
    assert good.gate_score > bad.gate_score
    assert good.passed_gate is True


def test_unknown_mode_raises(tiny_retriever):
    with pytest.raises(ValueError):
        tiny_retriever.search("x", mode="nope")
