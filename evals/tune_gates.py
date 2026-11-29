"""Tune the retrieval-gate thresholds on the DEV split only (no LLM, no secrets).

    python -m evals.tune_gates [--keep 1.0]

For every retrieval mode the gate score of each dev question is computed (reranker probability, dense
cosine or BM25 score, see src/retriever.py). The threshold is the largest value that still lets
`--keep` of the in-domain dev questions through, rounded down. The share of dev no-answer questions
(out-of-domain / unanswerable) that the gate alone would stop at that threshold is reported next to it.

The test split is never read here. Output: evals/results/gate_tuning_dev.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from src.config import RETRIEVAL_MODES, settings
from src.retriever import Retriever

from .retrieval_eval import load_questions

HERE = Path(__file__).resolve().parent
SETTING = {"dense": "gate_min_dense", "hybrid": "gate_min_dense", "bm25": "gate_min_bm25",
           "hybrid_rerank": "gate_min_rerank"}


def pick_threshold(in_domain_scores: list[float], keep: float, decimals: int) -> float:
    """Largest threshold (rounded down) that at least `keep` of the in-domain scores still pass."""
    if not 0 < keep <= 1:
        raise ValueError("keep must be in (0, 1]")
    s = sorted(in_domain_scores)
    n_may_fail = math.floor(len(s) * (1 - keep) + 1e-9)
    factor = 10 ** decimals
    return math.floor(s[n_may_fail] * factor) / factor


def share_below(scores: list[float], threshold: float) -> float | None:
    return round(sum(x < threshold for x in scores) / len(scores), 4) if scores else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=float, default=1.0, help="share of in-domain dev questions that must pass")
    ap.add_argument("--modes", nargs="*", default=list(RETRIEVAL_MODES))
    args = ap.parse_args()

    questions = load_questions(split="dev")
    retriever = Retriever()
    report = {"split": "dev", "keep": args.keep, "top_k": settings.top_k, "modes": {}}
    for mode in args.modes:
        retriever.warmup(mode)
        scores: dict[str, list[float]] = {"in_domain": [], "out_of_domain": [], "unanswerable": []}
        for q in questions:
            scores[q["type"]].append(retriever.search(q["question"], mode=mode, k=settings.top_k).gate_score)
        thr = pick_threshold(scores["in_domain"], args.keep, decimals=1 if mode == "bm25" else 2)
        current = getattr(settings, SETTING[mode])
        report["modes"][mode] = {
            "setting": SETTING[mode].upper(),
            "n_in_domain": len(scores["in_domain"]),
            "n_out_of_domain": len(scores["out_of_domain"]),
            "n_unanswerable": len(scores["unanswerable"]),
            "in_domain_score_min": round(min(scores["in_domain"]), 4),
            "in_domain_score_p05": round(sorted(scores["in_domain"])[len(scores["in_domain"]) // 20], 4),
            "tuned_threshold": thr,
            "in_domain_stopped_at_tuned": share_below(scores["in_domain"], thr),
            "out_of_domain_stopped_at_tuned": share_below(scores["out_of_domain"], thr),
            "unanswerable_stopped_at_tuned": share_below(scores["unanswerable"], thr),
            "configured_threshold": current,
            "in_domain_stopped_at_configured": share_below(scores["in_domain"], current),
            "out_of_domain_stopped_at_configured": share_below(scores["out_of_domain"], current),
            "unanswerable_stopped_at_configured": share_below(scores["unanswerable"], current),
        }
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "gate_tuning_dev.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
