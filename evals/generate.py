"""Build the eval set: LLM-generated questions from sampled chunks, then filtering and a fixed split.

    python -m evals.generate --n-candidates 520 --seed 13 --test-fraction 0.33

Stages (counts for every stage are written to evals/data/manifest.json):
  1. sample chunks (fixed seed, at most one chunk per document, no link-list sections)
  2. generate question + reference answer + verbatim evidence quote  (generator model)
  3. heuristic filters: skip flag, length, deictic wording, evidence quote must occur in the chunk
  4. near-duplicate removal (token Jaccard)
  5. answerability / self-containedness / triviality check by a SECOND model
  6. add hand-written out-of-domain and unanswerable questions, split dev / test by seed

All LLM calls go through the on-disk cache, so re-running is cheap and deterministic.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.config import CORPUS_COMMIT, settings
from src.llm import LLMClient, LLMError

from .ood_questions import OUT_OF_DOMAIN, UNANSWERABLE

DATA_DIR = Path(__file__).resolve().parent / "data"

GEN_SYSTEM = (
    "You write evaluation questions for a Kubernetes documentation assistant. You get one passage from "
    "the Kubernetes docs. Write ONE question that a real Kubernetes user could plausibly ask and that is "
    "fully answered by the passage. Requirements: the question must be self-contained (name the specific "
    "object, field, command or feature; never say 'the passage', 'this page', 'above' or similar); it must "
    "require a specific fact from the passage, not general knowledge; the reference answer must be 1-3 "
    "sentences and use only the passage; evidence_quote must be copied verbatim from the passage "
    "(one contiguous span of 8-40 words) and must contain the key fact. If the passage is a link list, "
    "boilerplate or otherwise unsuitable, set skip to true. "
    'Reply with a JSON object only: {"skip": false, "question": "...", "answer": "...", "evidence_quote": "..."}'
)

CHECK_SYSTEM = (
    "You validate evaluation questions for a Kubernetes documentation assistant. Given a passage, a "
    "question and a proposed answer, judge: answerable = the passage alone fully answers the question and "
    "the proposed answer is correct according to the passage; self_contained = the question is clear and "
    "specific without seeing the passage (a Kubernetes user could ask it out of the blue); trivial = the "
    "question gives away its own answer or can be answered by anyone without Kubernetes knowledge. "
    'Reply with a JSON object only: {"answerable": true|false, "self_contained": true|false, '
    '"trivial": true|false, "note": "<short>"}'
)

DEICTIC = re.compile(
    r"\b(the|this) (passage|page|document|text|section|excerpt|article|tutorial|example above)\b|"
    r"\b(mentioned|described|shown|listed) (above|below|here)\b|\baccording to the\b",
    re.I,
)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _chunk_no(chunk_id: str) -> int:
    return int(chunk_id.rsplit("#", 1)[1])


def load_spot_checks(path: Path | None = None) -> dict[str, dict]:
    """Side file with the agent's line-by-line checks, keyed by source chunk id (survives regeneration)."""
    path = path or DATA_DIR / "spot_checks.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _tokens(text: str) -> set[str]:
    return set(_norm(text).split())


def sample_chunks(chunks: list[dict], n: int, seed: int) -> list[dict]:
    eligible: dict[str, list[dict]] = {}
    for c in chunks:
        if not 80 <= c["n_words"] <= 230:
            continue
        if c["section"].endswith("What's next") or c["doc_id"].startswith("reference/glossary"):
            continue
        eligible.setdefault(c["doc_id"], []).append(c)
    rng = random.Random(seed)
    doc_ids = sorted(eligible)
    rng.shuffle(doc_ids)
    return [rng.choice(eligible[d]) for d in doc_ids[:n]]


def passage(c: dict) -> str:
    head = c["title"] + (f" > {c['section']}" if c["section"] else "")
    return f"Page: {head}\n\nPassage:\n{c['text']}"


def heuristic_reject(item: dict, chunk: dict) -> str | None:
    q, a, quote = item.get("question") or "", item.get("answer") or "", item.get("evidence_quote") or ""
    if item.get("skip") or not q or not a:
        return "generator_skipped"
    n = len(q.split())
    if n < 6 or n > 45:
        return "question_length"
    if DEICTIC.search(q):
        return "deictic_wording"
    if len(a.split()) < 3:
        return "answer_too_short"
    if len(quote.split()) < 5 or _norm(quote) not in _norm(chunk["text"]):
        return "evidence_quote_not_in_chunk"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-candidates", type=int, default=340)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--test-fraction", type=float, default=0.35)
    ap.add_argument("--generator", default="openai/gpt-oss-120b")
    ap.add_argument("--checker", default="meta-llama/llama-3.3-70b-instruct")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default=str(DATA_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    with (settings.index_dir / "chunks.jsonl").open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    sampled = sample_chunks(chunks, args.n_candidates, args.seed)
    llm = LLMClient()
    spot_checks = load_spot_checks()
    stats: dict[str, int] = {"sampled_chunks": len(sampled)}
    rejected: list[dict] = []

    def generate(c: dict):
        try:
            obj, _ = llm.chat_json(args.generator, GEN_SYSTEM, passage(c), max_tokens=1500, json_mode=True)
            return obj
        except LLMError as e:
            return {"skip": True, "error": str(e)}

    with ThreadPoolExecutor(args.workers) as pool:
        generated = list(pool.map(generate, sampled))
    print(f"generated {len(generated)} candidates", flush=True)

    kept: list[tuple[dict, dict]] = []
    seen: list[set[str]] = []
    for c, item in zip(sampled, generated):
        reason = "llm_error" if item.get("error") else heuristic_reject(item, c)
        if reason is None:
            toks = _tokens(item["question"])
            if any(len(toks & s) / max(1, len(toks | s)) >= 0.7 for s in seen):
                reason = "near_duplicate"
            else:
                seen.append(toks)
        if reason:
            stats[f"rejected_{reason}"] = stats.get(f"rejected_{reason}", 0) + 1
            rejected.append({"chunk_id": c["chunk_id"], "reason": reason, "question": item.get("question")})
        else:
            kept.append((c, item))
    stats["after_heuristics_and_dedupe"] = len(kept)
    print(f"after heuristics + dedupe: {len(kept)}", flush=True)

    def check(pair):
        c, item = pair
        user = f"{passage(c)}\n\nQuestion: {item['question']}\nProposed answer: {item['answer']}"
        try:
            obj, _ = llm.chat_json(args.checker, CHECK_SYSTEM, user, max_tokens=300, json_mode=True)
            return obj
        except LLMError as e:
            return {"error": str(e)}

    with ThreadPoolExecutor(args.workers) as pool:
        checks = list(pool.map(check, kept))

    items: list[dict] = []
    for (c, item), chk in zip(kept, checks):
        if chk.get("error"):
            reason = "checker_error"
        elif chk.get("answerable") is not True:
            reason = "checker_not_answerable"
        elif chk.get("self_contained") is not True:
            reason = "checker_not_self_contained"
        elif chk.get("trivial") is True:
            reason = "checker_trivial"
        else:
            reason = None
        if reason:
            stats[f"rejected_{reason}"] = stats.get(f"rejected_{reason}", 0) + 1
            rejected.append({"chunk_id": c["chunk_id"], "reason": reason, "question": item["question"],
                             "note": chk.get("note")})
            continue
        # Chunks overlap, so the evidence quote can legitimately also sit in a NEIGHBOUR of the source
        # chunk. Only neighbours count: a boilerplate quote repeated all over a long reference page must
        # not turn every chunk of that page into a gold chunk.
        quote = _norm(item["evidence_quote"])
        gold = [c["chunk_id"]] + [
            o["chunk_id"] for o in by_doc[c["doc_id"]]
            if abs(_chunk_no(o["chunk_id"]) - _chunk_no(c["chunk_id"])) == 1 and quote in _norm(o["text"])
        ]
        check = spot_checks.get(c["chunk_id"])
        if check and check.get("question") != item["question"].strip():
            check = None  # the question for this chunk changed since it was checked: the check is void
        items.append({
            "type": "in_domain",
            "question": item["question"].strip(),
            "reference_answer": item["answer"].strip(),
            "evidence_quote": item["evidence_quote"].strip(),
            "gold_chunk_ids": gold,
            "gold_doc_id": c["doc_id"],
            "source_url": c["url"],
            "expected": "answer",
            # true = the AI coding agent (not a human) read question, answer and passage line by line
            "agent_spot_checked": check is not None,
            "agent_spot_check": check["verdict"] if check else None,
        })
    stats["kept_in_domain"] = len(items)

    for kind, qs in (("out_of_domain", OUT_OF_DOMAIN), ("unanswerable", UNANSWERABLE)):
        for q in qs:
            items.append({
                "type": kind, "question": q, "reference_answer": None, "evidence_quote": None,
                "gold_chunk_ids": [], "gold_doc_id": None, "source_url": None,
                "expected": "no_answer", "agent_spot_checked": False, "agent_spot_check": None,
            })
    stats["out_of_domain"] = len(OUT_OF_DOMAIN)
    stats["unanswerable"] = len(UNANSWERABLE)

    rng = random.Random(args.seed)
    for kind in ("in_domain", "out_of_domain", "unanswerable"):  # stratified split
        group = [i for i in items if i["type"] == kind]
        order = list(range(len(group)))
        rng.shuffle(order)
        n_test = round(len(group) * args.test_fraction)
        for rank, idx in enumerate(order):
            group[idx]["split"] = "test" if rank < n_test else "dev"
    for n, item in enumerate(items, start=1):
        item["id"] = f"q-{n:04d}"
    stats["agent_spot_checked"] = sum(bool(i["agent_spot_checked"]) for i in items)
    stats["dev"] = sum(i["split"] == "dev" for i in items)
    stats["test"] = sum(i["split"] == "test" for i in items)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "questions.jsonl").open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (out_dir / "rejected.jsonl").open("w", encoding="utf-8") as f:
        for item in rejected:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    manifest = {
        "corpus_commit": CORPUS_COMMIT, "seed": args.seed, "test_fraction": args.test_fraction,
        "generator_model": args.generator, "checker_model": args.checker, "stages": stats,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
