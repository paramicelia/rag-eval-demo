"""Effect of int8 corpus vectors on retrieval (float32 vs int8, everything else identical).

    python -m evals.int8_eval --split test

The int8 arm sets retriever.embeddings = int8 / scale, exactly the score the Worker computes
(dot(query_unit_vector, row_int8) / scale). Both arms embed queries with the local model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.export_for_worker import quantize_int8
from src.config import settings
from src.retriever import Retriever

from .retrieval_eval import load_questions, retrieval_metrics

HERE = Path(__file__).resolve().parent
MODES = ("dense", "hybrid", "hybrid_rerank")
METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10")
CAVEAT = (
    "Queries are embedded by the local sentence-transformers model in both arms; the live Worker embeds "
    "queries with Workers AI bge-small (pooling cls), which is not compared here."
)


def dense_overlap(retriever: Retriever, emb_f: np.ndarray, emb_q: np.ndarray, questions: list[dict]) -> dict:
    ov10, ov30, maxdiff = [], [], 0.0
    for q in questions:
        v = retriever.embedder([settings.query_prefix + q["question"]])[0]
        v = v / max(float(np.linalg.norm(v)), 1e-9)
        sf, sq = emb_f @ v, emb_q @ v
        tf, tq = np.argsort(-sf)[:30], np.argsort(-sq)[:30]
        ov10.append(len(set(tf[:10]) & set(tq[:10])) / 10)
        ov30.append(len(set(tf) & set(tq)) / 30)
        maxdiff = max(maxdiff, float(np.abs(sf[tf] - sq[tf]).max()), float(np.abs(sf[tq] - sq[tq]).max()))
    return {"mean_top10_overlap": round(float(np.mean(ov10)), 4), "mean_top30_overlap": round(float(np.mean(ov30)), 4),
            "max_abs_score_diff_top30": round(maxdiff, 6)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--modes", nargs="*", default=list(MODES))
    args = ap.parse_args()
    questions = load_questions(None, args.split, "in_domain")
    retriever = Retriever()
    emb_f = retriever.embeddings
    q8, scale = quantize_int8(emb_f)
    emb_q = q8.astype(np.float32) / scale
    out: dict = {"split": args.split, "n": len(questions), "scale": scale, "caveat": CAVEAT, "modes": {}}
    for mode in args.modes:
        retriever.embeddings = emb_f
        f = retrieval_metrics(retriever, questions, mode)
        retriever.embeddings = emb_q
        i = retrieval_metrics(retriever, questions, mode)
        entry = {"float32": {m: f[m] for m in METRICS}, "int8": {m: i[m] for m in METRICS},
                 "delta": {m: round(i[m] - f[m], 4) for m in METRICS}}
        if mode == "dense":
            entry["overlap"] = dense_overlap(retriever, emb_f, emb_q, questions)
        out["modes"][mode] = entry
    (HERE / "results" / f"retrieval_int8_{args.split}.json").write_text(json.dumps(out, indent=2))
    print("| mode | arm | " + " | ".join(METRICS) + " |\n|" + "---|" * (len(METRICS) + 2))
    for mode, e in out["modes"].items():
        for arm in ("float32", "int8", "delta"):
            print(f"| {mode} | {arm} | " + " | ".join(str(e[arm][m]) for m in METRICS) + " |")
    if "dense" in out["modes"]:
        print(json.dumps(out["modes"]["dense"]["overlap"]))


if __name__ == "__main__":
    main()
