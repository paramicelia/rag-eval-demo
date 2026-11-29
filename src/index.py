"""Build and persist the retrieval index: normalized dense embeddings (numpy) + BM25 (bm25s).

Usage:  python -m src.index            (reads data/processed/chunks.jsonl, writes data/index/)

A plain numpy matrix is used instead of a vector database: ~7k chunks x 384 dims is a few MB,
brute-force cosine is < 5 ms on CPU, and there is nothing to operate on a small free host.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .config import settings
from .ingest import load_chunks

Embedder = Callable[[list[str]], np.ndarray]


def embed_text(chunk: dict) -> str:
    """Text that gets embedded / BM25-indexed: title and section give the chunk its context."""
    head = chunk["title"] + (" > " + chunk["section"] if chunk.get("section") else "")
    return f"{head}\n{chunk['text']}"


def default_embedder(model_name: str | None = None) -> Embedder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name or settings.embedding_model)

    def _embed(texts: list[str]) -> np.ndarray:
        return np.asarray(
            model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=len(texts) > 500),
            dtype=np.float32,
        )

    return _embed


def bm25_tokenize(texts: list[str]):
    import bm25s

    return bm25s.tokenize(texts, stopwords="en", show_progress=False)


def build_index(
    chunks: list[dict] | None = None,
    index_dir: Path | None = None,
    embedder: Embedder | None = None,
    source_manifest: dict | None = None,
) -> dict:
    import bm25s

    chunks = chunks if chunks is not None else load_chunks()
    index_dir = index_dir or settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    texts = [embed_text(c) for c in chunks]

    t0 = time.perf_counter()
    emb = (embedder or default_embedder())(texts)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = (emb / np.clip(norms, 1e-9, None)).astype(np.float32)
    t_embed = time.perf_counter() - t0
    np.save(index_dir / "embeddings.npy", emb)

    bm25_dir = index_dir / "bm25"
    if bm25_dir.exists():
        shutil.rmtree(bm25_dir)
    retriever = bm25s.BM25()
    retriever.index(bm25_tokenize(texts), show_progress=False)
    retriever.save(str(bm25_dir))

    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    manifest = dict(source_manifest or {})
    manifest.update(
        {
            "n_chunks": len(chunks),
            "embedding_model": settings.embedding_model,
            "embedding_dim": int(emb.shape[1]),
            "embed_seconds": round(t_embed, 1),
            "bm25": "bm25s (Lucene variant, English stopwords)",
        }
    )
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    src_manifest_path = settings.processed_dir / "manifest.json"
    src = json.loads(src_manifest_path.read_text()) if src_manifest_path.exists() else {}
    print(json.dumps(build_index(source_manifest=src), indent=2))
