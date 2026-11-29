"""End-to-end eval of one pipeline config on the eval set (LLM answers + LLM judge).

    python -m evals.run_eval --config hybrid_rerank__gpt-oss-20b --split test [--limit 20]

Per-question outputs go to evals/results/<config>__<split>.jsonl, the aggregate to
evals/results/<config>__<split>.json. The correctness judge is always a different model than the
generator. All LLM calls are cached on disk together with their original round-trip time, so the
latency figures survive cached re-runs: latency = local retrieval time + sum of the provider round
trips of the LLM calls of that question (successful attempt only, retries/backoff excluded).
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.llm import LLMClient, LLMError
from src.pipeline import Pipeline, PipelineConfig
from src.retriever import Retriever

from .retrieval_eval import first_rank, load_questions

HERE = Path(__file__).resolve().parent
JUDGE_MODEL = "meta-llama/llama-3.3-70b-instruct"

CONFIGS = {
    "dense__gpt-oss-20b": {"retrieval_mode": "dense", "generator_model": "openai/gpt-oss-20b"},
    "hybrid__gpt-oss-20b": {"retrieval_mode": "hybrid", "generator_model": "openai/gpt-oss-20b"},
    "hybrid_rerank__gpt-oss-20b": {"retrieval_mode": "hybrid_rerank", "generator_model": "openai/gpt-oss-20b"},
    "hybrid_rerank__gpt-oss-120b": {"retrieval_mode": "hybrid_rerank", "generator_model": "openai/gpt-oss-120b"},
}

CORRECTNESS_SYSTEM = (
    "You grade answers of a Kubernetes documentation assistant against a reference answer. "
    "correct = the answer states the key fact(s) of the reference and nothing that contradicts it "
    "(extra correct detail is fine); partially_correct = some key facts are missing or one detail is wrong; "
    "incorrect = the key fact is missing or contradicted. Grade the content, not the wording. "
    'Reply with a JSON object only: {"verdict": "correct"|"partially_correct"|"incorrect", "note": "<short>"}'
)


class LockedRetriever:
    """Serializes retrieval: tokenizers / torch models are not safe to share across threads."""

    def __init__(self, retriever: Retriever) -> None:
        self._retriever = retriever
        self._lock = threading.Lock()

    def search(self, *args, **kwargs):
        with self._lock:
            return self._retriever.search(*args, **kwargs)


def judge_correctness(llm: LLMClient, question: str, reference: str, answer: str) -> dict:
    user = f"Question: {question}\n\nReference answer: {reference}\n\nAssistant answer: {answer}"
    try:
        obj, _ = llm.chat_json(JUDGE_MODEL, CORRECTNESS_SYSTEM, user, max_tokens=300, json_mode=True)
        verdict = str(obj.get("verdict") or "").lower()
        return {"verdict": verdict if verdict in {"correct", "partially_correct", "incorrect"} else "judge_error"}
    except LLMError as e:
        return {"verdict": "judge_error", "error": str(e)}


def _pct(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(q * len(s)))], 1)


ERROR_REASONS = ("llm_error", "runner_error")


def aggregate(rows: list[dict]) -> dict:
    """Aggregate per-question rows. A question that ended in a pipeline error (LLM / runner failure) is
    neither an answer nor a refusal: it lowers the in-domain answer rate, is reported in its own error
    rate, and is left out of the refusal metrics (an outage must not look like perfect refusals)."""
    ind = [r for r in rows if r["type"] == "in_domain"]
    neg = [r for r in rows if r["type"] != "in_domain"]
    neg_scored = [r for r in neg if r["reason"] not in ERROR_REASONS]
    answered = [r for r in ind if r["decision"] == "answer"]
    ind_errors = [r for r in ind if r["reason"] in ERROR_REASONS]
    judged = any(r["correctness"] for r in answered)  # False e.g. for live_eval --no-judge
    correct = [r for r in answered if r["correctness"] == "correct"]
    partial = [r for r in answered if r["correctness"] == "partially_correct"]
    grounded_checked = [r for r in ind if r["grounding_verdict"]]
    timed = [r for r in rows if r["reason"] not in ERROR_REASONS]
    timed_answered = [r for r in timed if r["decision"] == "answer"]
    out = {
        "n_in_domain": len(ind),
        "n_no_answer_expected": len(neg),
        "n_no_answer_scored": len(neg_scored),
        "retrieval_recall@5": _pct(sum(r["gold_rank"] is not None and r["gold_rank"] <= 5 for r in ind), len(ind)),
        "answer_rate_in_domain": _pct(len(answered), len(ind)),
        "false_refusal_rate": _pct(len(ind) - len(answered) - len(ind_errors), len(ind)),
        "error_rate_in_domain": _pct(len(ind_errors), len(ind)),
        "correct_of_answered": _pct(len(correct), len(answered)) if judged else None,
        "correct_or_partial_of_answered": _pct(len(correct) + len(partial), len(answered)) if judged else None,
        "correct_of_all_in_domain": _pct(len(correct), len(ind)) if judged else None,
        "grounding_rate": _pct(
            sum(r["grounding_verdict"] == "grounded" for r in grounded_checked), len(grounded_checked)
        ),
        "refusal_accuracy_no_answer": _pct(sum(r["decision"] != "answer" for r in neg_scored), len(neg_scored)),
        "llm_errors": sum(r["reason"] == "llm_error" for r in rows),
        "judge_errors": sum(r["correctness"] == "judge_error" for r in rows),
        "runner_errors": sum(r["reason"] == "runner_error" for r in rows),
        "latency_n": len(timed),
        "latency_ms_p50_all": _quantile([r["latency_ms"] for r in timed], 0.5),
        "latency_ms_p95_all": _quantile([r["latency_ms"] for r in timed], 0.95),
        "latency_ms_p50_answered": _quantile([r["latency_ms"] for r in timed_answered], 0.5),
        "latency_ms_p95_answered": _quantile([r["latency_ms"] for r in timed_answered], 0.95),
        "mean_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in rows), 1) if rows else None,
        "mean_completion_tokens": round(statistics.mean(r["completion_tokens"] for r in rows), 1) if rows else None,
        "mean_cost_usd_list_price": round(statistics.mean(r["cost_usd"] for r in rows), 6) if rows else None,
        "decision_reasons": {},
    }
    for kind in ("out_of_domain", "unanswerable"):
        group = [r for r in neg_scored if r["type"] == kind]
        out[f"refusal_accuracy_{kind}"] = _pct(sum(r["decision"] != "answer" for r in group), len(group))
    for r in rows:
        key = f"{r['decision']}:{r['reason'] or '-'}"
        out["decision_reasons"][key] = out["decision_reasons"].get(key, 0) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--limit", type=int, default=None, help="first N questions of each type (smoke runs)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. 'smoke'")
    args = ap.parse_args()

    questions = load_questions(split=args.split)
    if args.limit:
        picked: list[dict] = []
        for kind in ("in_domain", "out_of_domain", "unanswerable"):
            group = [q for q in questions if q["type"] == kind]
            picked.extend(group[: args.limit if kind == "in_domain" else max(2, args.limit // 4)])
        questions = picked

    retriever = Retriever()
    retriever.warmup(CONFIGS[args.config]["retrieval_mode"])
    llm = LLMClient()
    config = PipelineConfig(judge_model=JUDGE_MODEL, **CONFIGS[args.config])
    pipeline = Pipeline(LockedRetriever(retriever), llm, config)

    def run_one(q: dict) -> dict:
        try:
            return _run_one(q)
        except Exception as e:  # one odd model output must not kill a whole config
            return {
                "id": q["id"], "type": q["type"], "question": q["question"], "decision": "refuse",
                "reason": "runner_error", "error": type(e).__name__, "answer": None, "citations": [],
                "retrieved": [], "gold_rank": None, "grounding_verdict": None, "confidence": None,
                "correctness": None, "total_ms": 0.0, "latency_ms": 0.0, "timings_ms": {},
                "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "any_cached": False,
            }

    def _run_one(q: dict) -> dict:
        out = pipeline.ask(q["question"])
        hits = (out.get("retrieval") or {}).get("hits") or []
        by_layer = out["usage"]["by_layer"]
        retrieval_ms = sum(ms for name, ms in out["timings_ms"].items() if name.startswith("retrieval."))
        row = {
            "id": q["id"], "type": q["type"], "question": q["question"],
            "decision": out["decision"], "reason": out["reason"], "answer": out["answer"],
            "citations": [c["chunk_id"] for c in out["citations"]],
            "retrieved": [h["chunk_id"] for h in hits],
            "gold_rank": first_rank([h["chunk_id"] for h in hits], set(q["gold_chunk_ids"])),
            "grounding_verdict": (out.get("grounding") or {}).get("verdict"),
            "confidence": out.get("confidence"),
            "correctness": None,
            "total_ms": out["timings_ms"]["total"], "timings_ms": out["timings_ms"],
            "latency_ms": round(retrieval_ms + sum(u.get("latency_ms", 0.0) for u in by_layer.values()), 1),
            "prompt_tokens": out["usage"]["prompt_tokens"], "completion_tokens": out["usage"]["completion_tokens"],
            "cost_usd": out["cost_estimate"]["usd"],
            "any_cached": any(u["cached"] for u in by_layer.values()),
        }
        if q["type"] == "in_domain" and out["decision"] == "answer":
            row["correctness"] = judge_correctness(llm, q["question"], q["reference_answer"], out["answer"])["verdict"]
        return row

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_one, questions))

    name = f"{args.config}__{args.split}" + (f"__{args.tag}" if args.tag else "")
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "config": args.config, "split": args.split, "limit": args.limit,
        **CONFIGS[args.config], "judge_model": JUDGE_MODEL, "workers": args.workers,
        "metrics": aggregate(rows),
    }
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
