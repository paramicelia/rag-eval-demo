"""Retrieval: dense (cosine), BM25, hybrid (reciprocal rank fusion), hybrid + cross-encoder rerank.

The embedder and reranker are injectable so unit tests run without downloading models.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .config import RETRIEVAL_MODES, settings
from .index import Embedder, bm25_tokenize, default_embedder, embed_text

Reranker = Callable[[str, list[str]], list[float]]


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    url: str
    title: str
    section: str
    text: str
    score: float  # the score the final ranking used (mode dependent)
    dense_score: float | None = None  # cosine similarity
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None  # cross-encoder probability in [0, 1]

    def to_dict(self, with_text: bool = True) -> dict:
        d = asdict(self)
        if not with_text:
            d.pop("text")
        return d


@dataclass
class RetrievalResult:
    hits: list[Hit]
    mode: str
    gate_score: float  # mode-specific score used by the retrieval gate
    gate_threshold: float
    timings_ms: dict = field(default_factory=dict)

    @property
    def passed_gate(self) -> bool:
        return bool(self.hits) and self.gate_score >= self.gate_threshold


def default_reranker(model_name: str | None = None) -> Reranker:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name or settings.reranker_model, max_length=512)

    def _rerank(query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        # this cross-encoder returns raw logits; map them to (0, 1) so the gate threshold is stable
        raw = model.predict([(query, p) for p in passages], batch_size=32, show_progress_bar=False)
        return [_sigmoid(float(x)) for x in np.asarray(raw).reshape(-1)]

    return _rerank


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(
        self,
        index_dir: Path | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        import bm25s

        self.index_dir = Path(index_dir or settings.index_dir)
        with (self.index_dir / "chunks.jsonl").open(encoding="utf-8") as f:
            self.chunks: list[dict] = [json.loads(line) for line in f if line.strip()]
        self.embeddings = np.load(self.index_dir / "embeddings.npy")
        self.bm25 = bm25s.BM25.load(str(self.index_dir / "bm25"))
        self.id_to_idx = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self._embedder = embedder
        self._reranker = reranker

    # lazy model loading: bm25-only mode never touches torch
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = default_embedder()
        return self._embedder

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = default_reranker()
        return self._reranker

    def warmup(self, mode: str | None = None) -> None:
        """Load the models needed by `mode` up front so the first real query is not slow."""
        self.search("warm up", mode=mode or settings.retrieval_mode, k=1)

    def _dense(self, query: str, k: int) -> tuple[list[int], np.ndarray]:
        q = self.embedder([settings.query_prefix + query])[0]
        q = q / max(float(np.linalg.norm(q)), 1e-9)
        sims = self.embeddings @ q
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [int(i) for i in top], sims

    def _bm25(self, query: str, k: int) -> tuple[list[int], dict[int, float]]:
        k = min(k, len(self.chunks))
        tokens = bm25_tokenize([query])
        try:
            idxs, scores = self.bm25.retrieve(tokens, k=k, show_progress=False)
        except Exception:  # query with no in-vocabulary tokens
            return [], {}
        pairs = [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if s > 0]
        return [i for i, _ in pairs], dict(pairs)

    def _hit(self, idx: int, score: float, **extra) -> Hit:
        c = self.chunks[idx]
        return Hit(
            chunk_id=c["chunk_id"], doc_id=c["doc_id"], url=c["url"], title=c["title"],
            section=c.get("section", ""), text=c["text"], score=float(score), **extra,
        )

    def search(self, query: str, mode: str | None = None, k: int | None = None) -> RetrievalResult:
        mode = mode or settings.retrieval_mode
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}; expected one of {RETRIEVAL_MODES}")
        k = k or settings.top_k
        cand_k = max(settings.candidate_k, k)
        timings: dict[str, float] = {}
        dense_idx: list[int] = []
        sims: np.ndarray | None = None
        bm25_idx: list[int] = []
        bm25_scores: dict[int, float] = {}

        if mode != "bm25":
            t = time.perf_counter()
            dense_idx, sims = self._dense(query, cand_k)
            timings["dense"] = (time.perf_counter() - t) * 1000
        if mode != "dense":
            t = time.perf_counter()
            bm25_idx, bm25_scores = self._bm25(query, cand_k)
            timings["bm25"] = (time.perf_counter() - t) * 1000

        def extras(i: int) -> dict:
            return {
                "dense_score": float(sims[i]) if sims is not None else None,
                "bm25_score": bm25_scores.get(i),
            }

        if mode == "dense":
            hits = [self._hit(i, sims[i], **extras(i)) for i in dense_idx[:k]]
            gate, thr = (hits[0].dense_score if hits else 0.0), settings.gate_min_dense
        elif mode == "bm25":
            hits = [self._hit(i, bm25_scores[i], **extras(i)) for i in bm25_idx[:k]]
            gate, thr = (hits[0].bm25_score if hits else 0.0), settings.gate_min_bm25
        else:
            fused = rrf_fuse([dense_idx, bm25_idx], k=settings.rrf_k)
            order = sorted(fused, key=lambda i: (-fused[i], i))
            if mode == "hybrid":
                hits = [self._hit(i, fused[i], rrf_score=fused[i], **extras(i)) for i in order[:k]]
                gate = max((h.dense_score or 0.0) for h in hits) if hits else 0.0
                thr = settings.gate_min_dense
            else:  # hybrid_rerank
                t = time.perf_counter()
                cands = order[:cand_k]
                raw = self.reranker(query, [embed_text(self.chunks[i]) for i in cands])
                probs = [float(x) for x in raw]  # reranker contract: relevance in [0, 1]
                ranked = sorted(zip(cands, probs), key=lambda p: (-p[1], p[0]))[:k]
                timings["rerank"] = (time.perf_counter() - t) * 1000
                hits = [self._hit(i, p, rrf_score=fused[i], rerank_score=p, **extras(i)) for i, p in ranked]
                gate, thr = (hits[0].rerank_score if hits else 0.0), settings.gate_min_rerank

        return RetrievalResult(
            hits=hits, mode=mode, gate_score=float(gate or 0.0), gate_threshold=thr,
            timings_ms={name: round(ms, 2) for name, ms in timings.items()},
        )
