"""Build the small, deterministic fixture used by the CI retrieval smoke gate.

    python scripts/make_smoke_fixture.py

Picks 20 in-domain dev questions (seed 13), keeps every chunk of their gold documents plus every
chunk of 30 other random documents, and writes evals/fixtures/smoke/{chunks,questions}.jsonl.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 13
N_QUESTIONS = 20
N_EXTRA_DOCS = 30
OUT = ROOT / "evals" / "fixtures" / "smoke"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(SEED)
    all_questions = read_jsonl(ROOT / "evals" / "data" / "questions.jsonl")
    questions = [q for q in all_questions if q["type"] == "in_domain" and q["split"] == "dev"]
    chunks = read_jsonl(ROOT / "data" / "index" / "chunks.jsonl")
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)

    questions = [q for q in questions if q["gold_doc_id"] in by_doc]
    questions.sort(key=lambda q: q["id"])
    picked = rng.sample(questions, N_QUESTIONS)
    picked.sort(key=lambda q: q["id"])
    gold_docs = {q["gold_doc_id"] for q in picked}
    others = sorted(set(by_doc) - gold_docs)
    keep_docs = gold_docs | set(rng.sample(others, N_EXTRA_DOCS))

    kept = [c for c in chunks if c["doc_id"] in keep_docs]
    ids = {c["chunk_id"] for c in kept}
    assert all(g in ids for q in picked for g in q["gold_chunk_ids"]), "gold chunk missing from fixture"

    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "chunks.jsonl", kept)
    write_jsonl(OUT / "questions.jsonl", picked)
    size = (OUT / "chunks.jsonl").stat().st_size + (OUT / "questions.jsonl").stat().st_size
    print(f"{len(picked)} questions, {len(keep_docs)} docs, {len(kept)} chunks, {size} bytes")


if __name__ == "__main__":
    main()
