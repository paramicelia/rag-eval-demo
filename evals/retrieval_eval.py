"""Retrieval-only metrics (no LLM, no secrets): recall@1/5/10 and MRR@10 per retrieval mode.

    python -m evals.retrieval_eval --split test

A question counts as a hit at k when any of its gold chunk ids is in the top k (chunk level).
Doc-level recall (the gold document appears in the top k) is reported as a looser sanity metric.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from src.config import RETRIEVAL_MODES
from src.retriever import Retriever

HERE = Path(__file__).resolve().parent
KS = (1, 5, 10)


def load_questions(path: Path | None = None, split: str | None = None, kind: str | None = None) -> list[dict]:
    path = path or HERE / "data" / "questions.jsonl"
    with path.open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    return [i for i in items if (split in (None, "all") or i["split"] == split) and (kind is None or i["type"] == kind)]


def first_rank(ranked: list[str], gold: set[str]) -> int | None:
    for rank, cid in enumerate(ranked, start=1):
        if cid in gold:
            return rank
    return None


def retrieval_metrics(retriever: Retriever, questions: list[dict], mode: str, max_k: int = 10) -> dict:
    retriever.warmup(mode)
    ranks: list[int | None] = []
    doc_ranks: list[int | None] = []
    latencies: list[float] = []
    for q in questions:
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], mode=mode, k=max_k).hits
        latencies.append((time.perf_counter() - t0) * 1000)
        ranks.append(first_rank([h.chunk_id for h in hits], set(q["gold_chunk_ids"])))
        doc_ranks.append(first_rank([h.doc_id for h in hits], {q["gold_doc_id"]}))
    n = max(1, len(questions))
    out = {"mode": mode, "n": len(questions)}
    for k in KS:
        out[f"recall@{k}"] = round(sum(r is not None and r <= k for r in ranks) / n, 4)
        out[f"doc_recall@{k}"] = round(sum(r is not None and r <= k for r in doc_ranks) / n, 4)
    out["mrr@10"] = round(sum(1 / r for r in ranks if r is not None and r <= 10) / n, 4)
    lat = sorted(latencies)
    out["latency_ms_p50"] = round(statistics.median(lat), 1) if lat else None
    out["latency_ms_p95"] = round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--modes", nargs="*", default=list(RETRIEVAL_MODES))
    ap.add_argument("--questions", default=None)
    ap.add_argument("--min-recall-at-5", type=float, default=None, help="exit 1 if the last mode is below this")
    ap.add_argument("--no-save", action="store_true", help="do not write evals/results/retrieval_<split>.json")
    args = ap.parse_args()

    questions = load_questions(Path(args.questions) if args.questions else None, args.split, "in_domain")
    retriever = Retriever()
    results = [retrieval_metrics(retriever, questions, mode) for mode in args.modes]
    if not args.no_save:
        out_dir = HERE / "results"
        out_dir.mkdir(exist_ok=True)
        (out_dir / f"retrieval_{args.split}.json").write_text(json.dumps(results, indent=2))

    cols = ["mode", "n", "recall@1", "recall@5", "recall@10", "mrr@10", "doc_recall@5"]
    cols += ["latency_ms_p50", "latency_ms_p95"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in results:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    if args.min_recall_at_5 is not None and results and results[-1]["recall@5"] < args.min_recall_at_5:
        raise SystemExit(f"release gate failed: recall@5 {results[-1]['recall@5']} < {args.min_recall_at_5}")


if __name__ == "__main__":
    main()
