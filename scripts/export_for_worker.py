"""Export the chunk texts for the Cloudflare Worker ingest endpoint (text only, no vectors).

    python scripts/export_for_worker.py [--part-size 100] [--out-dir deploy/data]

Reads data/index/chunks.jsonl (built by `python -m src.index`) and writes
deploy/data/chunks-000.jsonl, chunks-001.jsonl, ... with `--part-size` chunks each, plus
deploy/data/manifest.json. Each line is {"id", "doc_path", "title", "section", "url", "text"}:
the columns of the worker's D1 `chunks` table. The worker embeds the text itself with the same
embedding model as the local index, so the ids match the gold chunk ids of the eval set.

It also writes the int8-quantized corpus embeddings for in-Worker vector search:

- emb-int8.bin: raw bytes, no header, row-major, N rows x 384 dims, dtype int8. Source is
  data/index/embeddings.npy (float32, L2-normalized, same row order as chunks.jsonl). One global
  scale = 127 / max(abs(emb)); q = clip(rint(emb * scale), -127, 127).
- ids.json: {"n", "dim", "dtype", "scale", "embedding_model", "query_prefix", "ids"} with the chunk
  ids in row order (compact JSON).
- The Worker scores a row as dot(query_float32_unit_vector, row_int8) / scale, which approximates
  the cosine similarity.

The exported text is Kubernetes documentation (CC BY 4.0, see DATA_LICENSE.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def quantize_int8(emb: np.ndarray) -> tuple[np.ndarray, float]:
    """Global-scale int8 quantization: returns (int8 array, scale); float ~= int8 / scale."""
    emb = np.asarray(emb, dtype=np.float32)
    peak = float(np.max(np.abs(emb))) if emb.size else 0.0
    scale = 127.0 / peak if peak > 0 else 1.0
    q = np.clip(np.rint(emb * scale), -127, 127).astype(np.int8)
    return q, scale


def to_row(chunk: dict) -> dict:
    return {
        "id": chunk["chunk_id"], "doc_path": chunk["doc_id"], "title": chunk["title"],
        "section": chunk.get("section", ""), "url": chunk["url"], "text": chunk["text"],
    }


def export(chunks: list[dict], out_dir: Path, part_size: int = 100, corpus_commit: str | None = None,
           embeddings: np.ndarray | None = None) -> dict:
    if part_size < 1:
        raise ValueError("part_size must be >= 1")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("chunks-*.jsonl"):  # a smaller re-export must not leave stale parts behind
        old.unlink()
    parts = [chunks[i:i + part_size] for i in range(0, len(chunks), part_size)]
    for n, part in enumerate(parts):
        with (out_dir / f"chunks-{n:03d}.jsonl").open("w", encoding="utf-8") as f:
            for chunk in part:
                f.write(json.dumps(to_row(chunk), ensure_ascii=False) + "\n")
    manifest = {
        "n_chunks": len(chunks), "n_parts": len(parts), "part_size": part_size,
        "corpus_commit": corpus_commit, "license": "CC BY 4.0 (The Kubernetes Authors)",
    }
    if embeddings is not None:
        if len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks must have the same number of rows")
        q, scale = quantize_int8(embeddings)
        (out_dir / "emb-int8.bin").write_bytes(np.ascontiguousarray(q).tobytes())
        ids = {"n": int(q.shape[0]), "dim": int(q.shape[1]), "dtype": "int8", "scale": scale,
               "embedding_model": EMBEDDING_MODEL, "query_prefix": QUERY_PREFIX,
               "ids": [c["chunk_id"] for c in chunks]}
        (out_dir / "ids.json").write_text(json.dumps(ids, separators=(",", ":")))
        manifest.update({"emb_file": "emb-int8.bin", "ids_file": "ids.json", "emb_bytes": int(q.nbytes),
                         "scale": scale})
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", default=str(ROOT / "data" / "index"))
    ap.add_argument("--out-dir", default=str(ROOT / "deploy" / "data"))
    ap.add_argument("--part-size", type=int, default=100)
    args = ap.parse_args()
    index_dir = Path(args.index_dir)
    with (index_dir / "chunks.jsonl").open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    index_manifest = index_dir / "manifest.json"
    commit = json.loads(index_manifest.read_text()).get("corpus_commit") if index_manifest.exists() else None
    emb = np.load(index_dir / "embeddings.npy")
    print(json.dumps(export(chunks, Path(args.out_dir), args.part_size, commit, emb), indent=2))


if __name__ == "__main__":
    main()
