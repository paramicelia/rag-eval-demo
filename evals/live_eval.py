"""Run the eval set against a DEPLOYED `/ask` endpoint and compute the same metrics as run_eval.

    python -m evals.live_eval --base-url https://rag-eval-demo.<subdomain>.workers.dev --split test

The deployed service does everything (retrieval, generation, gates). This script only sends the
questions one by one (with a pause, to stay under the public demo's rate limit), then grades answer
correctness with the same judge model as the offline eval. The judge needs LLM_API_KEY; use
`--no-judge` to skip it. Latency here is the client-side round trip, i.e. what a user of the demo sees.

Outputs: evals/results/live__<split>.jsonl and evals/results/live__<split>.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from src.llm import LLMClient

from .retrieval_eval import first_rank, load_questions
from .run_eval import JUDGE_MODEL, aggregate, judge_correctness

HERE = Path(__file__).resolve().parent


def ask_one(
    client: httpx.Client,
    base_url: str,
    q: dict,
    max_retries: int = 4,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """POST one question to /ask and map the response to the row format of run_eval."""
    row = {
        "id": q["id"], "type": q["type"], "question": q["question"], "decision": "refuse",
        "reason": "runner_error", "answer": None, "citations": [], "retrieved": [], "gold_rank": None,
        "grounding_verdict": None, "confidence": None, "correctness": None, "total_ms": 0.0,
        "latency_ms": 0.0, "timings_ms": {}, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0,
        "any_cached": False,
    }
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            r = client.post(f"{base_url.rstrip('/')}/ask", json={"question": q["question"]})
        except httpx.HTTPError as e:
            row["error"] = f"network error: {type(e).__name__}"
            sleep(2.0 * (attempt + 1))
            continue
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        if r.status_code == 429:  # rate limited: wait as told (capped), then try again
            row["error"] = "HTTP 429"
            try:
                wait = float(r.headers.get("Retry-After", "5"))
            except ValueError:
                wait = 5.0
            sleep(min(max(wait, 1.0), 90.0))
            continue
        if r.status_code != 200:
            row["error"] = f"HTTP {r.status_code}"
            sleep(2.0 * (attempt + 1))
            continue
        try:
            out = r.json()
        except ValueError:
            row["error"] = "response is not JSON"
            break
        hits = [h.get("chunk_id") for h in ((out.get("retrieval") or {}).get("hits") or [])]
        usage = out.get("usage") or {}
        row.update({
            "decision": out.get("decision") or "refuse", "reason": out.get("reason"),
            "answer": out.get("answer"),
            "citations": [c.get("chunk_id") for c in out.get("citations") or []],
            "retrieved": hits,
            "gold_rank": first_rank(hits, set(q["gold_chunk_ids"])),
            "grounding_verdict": (out.get("grounding") or {}).get("verdict"),
            "confidence": out.get("confidence"),
            "total_ms": (out.get("timings_ms") or {}).get("total", 0.0),  # server-side total
            "latency_ms": elapsed_ms,  # client-side round trip
            "timings_ms": out.get("timings_ms") or {},
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "cost_usd": float((out.get("cost_estimate") or {}).get("usd") or 0.0),
        })
        row.pop("error", None)
        break
    return row


def run_live(
    questions: list[dict],
    client: httpx.Client,
    base_url: str,
    judge: LLMClient | None,
    delay_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    on_row: Callable[[dict], None] | None = None,
) -> list[dict]:
    rows = []
    for n, q in enumerate(questions):
        if n and delay_s:
            sleep(delay_s)
        row = ask_one(client, base_url, q, sleep=sleep)
        if judge is not None and q["type"] == "in_domain" and row["decision"] == "answer" and row["answer"]:
            verdict = judge_correctness(judge, q["question"], q["reference_answer"], row["answer"])
            row["correctness"] = verdict["verdict"]
        rows.append(row)
        if on_row is not None:  # lets the caller persist each row as soon as it exists
            on_row(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="e.g. https://rag-eval-demo.<subdomain>.workers.dev")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    ap.add_argument("--delay", type=float, default=1.0, help="pause between requests in seconds")
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM correctness judge")
    ap.add_argument("--token-env", default="LIVE_EVAL_TOKEN",
                    help="name of an env var holding the admin bearer token; when set, the run is exempt from the "
                         "public rate limits of the Worker (the token is never printed or stored)")
    args = ap.parse_args()

    questions = load_questions(split=args.split)
    if args.limit:
        questions = questions[: args.limit]
    judge = None if args.no_judge else LLMClient()
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    name = f"live__{args.split}"
    token = os.environ.get(args.token_env, "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    # rows are written one by one: an interrupted, rate-limited run keeps what it already has
    http = httpx.Client(timeout=args.timeout, headers=headers)
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f, http as client:

        def write_row(row: dict) -> None:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        rows = run_live(questions, client, args.base_url, judge, delay_s=args.delay, on_row=write_row)
    summary = {
        "config": "live", "base_url": args.base_url, "split": args.split, "limit": args.limit,
        "judge_model": None if args.no_judge else JUDGE_MODEL, "latency": "client-side round trip",
        "metrics": aggregate(rows),
    }
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
