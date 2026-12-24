# rag-eval-demo

[![CI](https://github.com/paramicelia/rag-eval-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/paramicelia/rag-eval-demo/actions/workflows/ci.yml)

Question answering over the Kubernetes documentation with **hybrid retrieval, reranking, guardrail layers
and a measured eval suite**. The point of the repository is not the chatbot, it is the evidence around it:
a 329-question eval set with a held-out test split, real numbers for three local configurations and for
the deployed service, a CI release gate, per-layer tracing, and a public deployment on the Cloudflare
Workers free plan.

**Live demo:** https://rag-eval-demo.paramicelia-rag.workers.dev (public, rate limited: 20 questions per
hour per IP, 300 per day in total)

<img src="docs/img/live-ui.png" alt="Live demo: an answer with numbered sources, the decision badge and per-layer timings" width="640">

Headline numbers on the held-out test split (97 in-domain and 11 no-answer questions), all from
[evals/RESULTS.md](evals/RESULTS.md):

| | local `hybrid_rerank__gpt-oss-20b` | live Worker |
|---|---|---|
| correct answers, of all in-domain questions (LLM judge) | 90.7% (88/97) | 90.7% (88/97) |
| in-domain questions wrongly refused | 6.2% (6/97) | 6.2% (6/97) |
| no-answer questions correctly not answered | 100.0% (11/11) | 100.0% (11/11) |

- Hybrid retrieval + rerank beats dense-only by 6 questions of end-to-end correctness (88 vs 82 of 97).
- The eval caught a real defect: with the larger `gpt-oss-120b` the pipeline refuses 39.2% of the in-domain
  questions, most of them at the out-of-domain check ([details](#end-to-end)).
- The numbers are small-sample, synthetic-question, LLM-judged numbers. Everything the demo is *not* is
  listed under [Limitations](#limitations). Read that section before trusting any number here.

## What is in the box

| Area | What it does |
|---|---|
| Corpus | Kubernetes docs (`content/en/docs`, CC BY 4.0) at a pinned commit: 745 pages, 6,807 chunks |
| Retrieval | dense (`BAAI/bge-small-en-v1.5`), BM25, hybrid (reciprocal rank fusion), hybrid + cross-encoder rerank |
| Guardrails | out-of-domain check, retrieval score gate, cited generation, grounding judge (different model), confidence gate |
| Evals | 295 in-domain + 34 no-answer questions, dev / held-out test split, retrieval and end-to-end metrics, the same split run against the live URL, LLM calls cached on disk |
| CI | ruff, unit tests with fakes, a retrieval smoke gate that fails the build below recall@5 0.90, Worker tests and bundle check |
| Observability | OpenTelemetry span per pipeline layer (Python, seen in Arize Phoenix), one structured JSON log line per request (Worker) |
| Deployment | one Cloudflare Worker: Workers AI embeddings + reranker, D1 (FTS5) for BM25, brute-force int8 vector scan in the isolate |

## Architecture

Two stacks share the pipeline logic and the prompts. The **local stack** (Python) is where the
configurations were compared. The **live stack** is a port to the Cloudflare free plan; it differs in three
components (reranker, BM25 engine, query embedding runtime) and was evaluated separately against its public
URL (column "live Worker" below).

### Local eval stack (Python)

```mermaid
flowchart TD
    Q["Question"] --> OOD{"1. Out-of-domain check<br/>LLM classifier"}
    OOD -- out of domain --> R1["refuse: out_of_domain"]
    OOD -- in domain --> RET["2. Retrieval<br/>dense top 30 (bge-small, numpy)<br/>+ BM25 top 30 (bm25s)<br/>RRF fusion, rerank (ms-marco-MiniLM-L-6-v2), top 5"]
    RET --> GATE{"Retrieval gate<br/>best rerank score at least 0.52<br/>(tuned on dev)"}
    GATE -- below --> R2["not_in_docs: low_retrieval"]
    GATE -- pass --> GEN["3. Generation with citations<br/>gpt-oss-20b, JSON output"]
    GEN -- model abstains --> R3["not_in_docs: model_abstained"]
    GEN --> GR{"4. Grounding judge<br/>llama-3.3-70b"}
    GR -- not fully grounded --> R4["refuse: ungrounded"]
    GR -- grounded --> CONF{"5. Confidence gate<br/>has citations, confidence at least 0.5"}
    CONF -- fail --> R5["refuse: low_confidence"]
    CONF -- pass --> A["answer + citations + timings + token usage + cost estimate"]
```

### Live stack (Cloudflare Worker, free plan)

```mermaid
flowchart TD
    U["Browser UI at /"] -->|"POST /ask"| W["Worker"]
    W --> RL{"Rate limit in D1<br/>20 per IP per hour, 300 per day globally"}
    RL -- over --> E429["429 + Retry-After"]
    RL -- ok --> P["Same 5 layers as the Python pipeline<br/>(prompts and prices generated from the Python source)"]
    P --> EMB["Workers AI<br/>@cf/baai/bge-small-en-v1.5 (pooling cls)"]
    EMB --> SCAN["Brute-force scan in the isolate<br/>6,807 x 384 int8 vectors, top 30"]
    P --> FTS["D1 FTS5 bm25(), top 30"]
    SCAN --> RRF["RRF fusion"]
    FTS --> RRF
    RRF --> RR["Workers AI<br/>@cf/baai/bge-reranker-base, top 5<br/>retrieval gate 0.2 (not tuned)"]
    RR --> LLM["OpenAI-compatible LLM endpoint<br/>gpt-oss-20b generator, llama-3.3-70b judge"]
    LLM --> OUT["JSON: answer, citations, decision, per-layer timings, tokens, cost estimate"]
    W -.-> LOG["One structured JSON log line per request<br/>(Workers Logs)"]
    GH["raw.githubusercontent.com<br/>deploy/data: emb-int8.bin, ids.json, chunks-NNN.jsonl"] -.->|"once per isolate / at ingest"| W
```

Why no vector database: 6,807 x 384 int8 values are 2.6 MB. A full scan costs about 1.7 ms of CPU on a laptop
(see [benchmark](#int8-scan-benchmark)), which is cheaper to operate than any index.

## Eval results

The table rows below are copied from [evals/RESULTS.md](evals/RESULTS.md), which is generated by
`python -m evals.report` from the result files in `evals/results/`. Held-out **test** split: 97 in-domain and
11 no-answer questions.

### End to end

Three local configurations (`<retrieval mode>__<generator>`) and the deployed Worker.

| metric | `dense__gpt-oss-20b` | `hybrid_rerank__gpt-oss-20b` | `hybrid_rerank__gpt-oss-120b` | live Worker |
|---|---|---|---|---|
| gold passage in the 5 passages given to the generator (stopped before retrieval = miss) | 90.7% (88/97) | 92.8% (90/97) | 75.3% (73/97) | 93.8% (91/97) |
| answered (in-domain) | 88.7% (86/97) | 93.8% (91/97) | 60.8% (59/97) | 93.8% (91/97) |
| false refusal rate (in-domain, pipeline errors not counted) | 11.3% (11/97) | 6.2% (6/97) | 39.2% (38/97) | 6.2% (6/97) |
| correct, of answered | 95.3% | 96.7% | 93.2% | 96.7% |
| correct, of all in-domain | 84.5% (82/97) | 90.7% (88/97) | 56.7% (55/97) | 90.7% (88/97) |
| grounding rate (judge says fully grounded) | 98.9% | 100.0% | 98.3% | 98.9% |
| refusal accuracy, all no-answer | 100.0% (11/11) | 100.0% (11/11) | 100.0% (11/11) | 100.0% (11/11) |
| latency p50 / p95, all questions (s) | 6.5 / 16.9 | 5.6 / 9.6 | 5.8 / 10.5 | 6.5 / 14.7 |
| mean prompt / completion tokens per question | 2394 / 345 | 2532 / 349 | 1853 / 106 | 2678 / 367 |
| mean est. cost per question (USD, list price) | $0.000700 | $0.000739 | $0.000704 | $0.000781 |
| LLM / judge / runner errors | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

In-domain questions that were NOT answered, by the layer that stopped them (count):

| stopped by | `dense__gpt-oss-20b` | `hybrid_rerank__gpt-oss-20b` | `hybrid_rerank__gpt-oss-120b` | live Worker |
|---|---|---|---|---|
| low_retrieval | 2 | 0 | 0 | 0 |
| model_abstained | 4 | 2 | 15 | 1 |
| out_of_domain | 4 | 4 | 22 | 4 |
| ungrounded | 1 | 0 | 1 | 1 |

What these numbers say:

- **Hybrid + rerank beats dense-only** by about 6 points of end-to-end correctness with the same generator
  (90.7% vs 84.5%). With 97 questions that is 6 questions; treat it as a direction, not a precise effect.
- **The larger generator over-refuses.** `hybrid_rerank__gpt-oss-120b` leaves 38 of 97 in-domain questions
  unanswered (39.2%, against 6.2% for the 20b model on the same retrieval). In this config `gpt-oss-120b`
  also runs the out-of-domain check and stops 22 in-domain questions there (the 20b model stops 4); it
  abstains on 15 more at generation. When it does answer it is fine (93.2% correct of answered). The
  out-of-domain prompt is an untuned default, so this is a prompt problem found by the eval, not a
  statement about the model.
- **The live Worker lands on the same headline counts as the local `hybrid_rerank__gpt-oss-20b` config**
  (91 answered, 88 correct, 11 of 11 no-answer questions not answered) with a different reranker, BM25
  engine and gate. The two runs are not identical question by question: comparing the two `.jsonl` result
  files, the final decision is the same for 104 of 108 questions (93 of 97 in-domain); each stack answers
  two in-domain questions that the other one does not answer. With one run per stack and non-deterministic LLM
  output, part of that difference is run-to-run noise.

How to read the **live Worker** column:

- It is one run of `python -m evals.live_eval --base-url <live URL> --split test --token-env LIVE_EVAL_TOKEN`
  on 2026-11-29: the 108 test questions sent to the public `/ask` endpoint one at a time, answers graded by
  the same judge model as the local runs. The admin token exempts the run from the public rate limits;
  nothing else changes for an authenticated request.
- Latency there is the **client-side HTTP round trip, measured from Spain**, with sequential requests. The
  local columns are local retrieval time plus LLM provider round trips with 4 questions in parallel. The
  latency rows are therefore not comparable across the two kinds of column.

### Retrieval only (test split, chunk level, no LLM)

| mode | n | recall@1 | recall@5 | recall@10 | mrr@10 | doc_recall@5 | latency_ms_p50 | latency_ms_p95 |
|---|---|---|---|---|---|---|---|---|
| dense | 97 | 0.7216 | 0.9485 | 0.9794 | 0.8225 | 0.9691 | 14.0 | 19.5 |
| bm25 | 97 | 0.7835 | 0.9175 | 0.9381 | 0.8445 | 0.9588 | 0.3 | 0.5 |
| hybrid | 97 | 0.8041 | 0.9588 | 0.9588 | 0.872 | 0.9794 | 15.5 | 23.2 |
| hybrid_rerank | 97 | 0.8763 | 0.9691 | 0.9794 | 0.916 | 0.9794 | 117.2 | 141.1 |

Local stack, local CPU time on an Apple Silicon laptop.

### Effect of int8 quantization (what the live Worker stores)

Corpus vectors quantized to int8 with one global scale, queries unchanged. Same test split.

| mode | arm | recall@1 | recall@5 | recall@10 | mrr@10 |
|---|---|---|---|---|---|
| dense | float32 | 0.7216 | 0.9485 | 0.9794 | 0.8225 |
| dense | int8 | 0.7216 | 0.9588 | 0.9794 | 0.8254 |
| hybrid | float32 | 0.8041 | 0.9588 | 0.9588 | 0.872 |
| hybrid | int8 | 0.8041 | 0.9588 | 0.9588 | 0.8711 |
| hybrid_rerank | float32 | 0.8763 | 0.9691 | 0.9794 | 0.916 |
| hybrid_rerank | int8 | 0.8763 | 0.9794 | 0.9897 | 0.9194 |

The differences are one question in either direction (0.0103 = 1 of 97): quantization is neutral for recall
on this set. Dense top-10 overlap between float32 and int8 is 0.9722, the largest score difference in the
top 30 is 0.0042. On the dev split (198 questions) the deltas are between -0.0101 and +0.0050
(`evals/results/retrieval_int8_dev.json`). Queries were embedded by the local model in both arms of this
comparison.

### Live Worker: where the time goes

Server-side milliseconds per layer, from the `timings_ms` field of the 108 `/ask` responses of the live run.
A layer is missing from a response when an earlier layer stopped the question.

| layer | responses | p50 | p95 | max |
|---|---|---|---|---|
| `ood` | 108 | 1084 | 2881 | 6236 |
| `retrieval` | 98 | 913 | 1925 | 2266 |
| `retrieval.embed` | 98 | 75 | 111 | 186 |
| `retrieval.dense` | 98 | 0 | 0 | 0 |
| `retrieval.bm25` | 98 | 118 | 128 | 136 |
| `retrieval.fetch` | 98 | 132 | 148 | 239 |
| `retrieval.rerank` | 98 | 584 | 1561 | 1948 |
| `generation` | 97 | 1706 | 4142 | 8578 |
| `grounding` | 92 | 2460 | 11287 | 38724 |
| `total` | 108 | 6438 | 14634 | 42871 |

- p50 and p95 in this table and in the end-to-end latency rows come from `_quantile` in `evals/run_eval.py`:
  the value at sorted index int(q * n), no interpolation, so p50 of an even count is the upper middle value.
- The three LLM calls dominate. Retrieval is under one second at the median, and more than half of that is
  the Workers AI reranker call. The tail comes from the LLM endpoint: the slowest request spent 38.7 s in
  the grounding judge.
- **`retrieval.dense` reads 0 ms in all 98 responses, and that is not a measurement.** On Cloudflare
  Workers `Date.now()` does not advance during pure CPU work (platform timer behavior), so a step without
  I/O always shows 0. The scan cost is known only from the off-platform benchmark below.

### int8 scan benchmark

`cd deploy/cloudflare && npm run bench`: 300 random queries against the real `deploy/data/emb-int8.bin`
(6,807 x 384), dot products plus top-30 selection. The numbers are from one local run on 2026-11-29
(Node v24.19.0, Apple M5 Pro); the output is not stored in the repository, re-run the command to reproduce:

| | ms |
|---|---|
| scan p50 (warmed-up JIT) | 1.72 |
| scan p95 | 1.79 |
| scan max | 2.14 |
| first scan of the process, before JIT warm-up | 2.80 |
| `ids.json` parse (once per isolate) | 0.45 |

Node and the Workers runtime both use V8, but this is a laptop, not Cloudflare hardware. The number shows
the scan is in the low milliseconds against the free plan's 10 ms CPU budget; CPU time on Cloudflare itself
was not measured (see [Limitations](#limitations)).

## How the evals work

1. **Question generation** (`evals/generate.py`): 520 passages are sampled (one per document),
   `gpt-oss-120b` writes a question, a reference answer and an evidence quote for each. Heuristics drop
   quotes that are not in the passage, deictic wording and duplicates; a second model (`llama-3.3-70b`)
   rejects questions that are not self-contained. 295 of 520 survive.
2. **No-answer questions** (`evals/ood_questions.py`): 18 out-of-domain and 16 unanswerable questions
   (invented Kubernetes features) that must not be answered.
3. **Split**: seed 13, stratified by type, dev 221 / test 108 (32.8% held out). Thresholds are tuned on dev
   only (`evals/tune_gates.py`); test is used for reporting.
4. **Metrics**: recall@1/5/10 and MRR@10 for retrieval (`evals/retrieval_eval.py`); answer correctness by an
   LLM judge against the reference answer (judge model is never the generator under test), grounding rate,
   refusal accuracy, false refusal rate, latency and tokens (`evals/run_eval.py`).
5. **Spot check**: 30 questions were read line by line by the AI coding agent that built the repository,
   not by a human: 27 ok, 3 with an issue ([evals/REVIEW_NOTES.md](evals/REVIEW_NOTES.md)). The field in
   the data is called `agent_spot_checked` for that reason.
6. **Live eval** (`evals/live_eval.py --base-url <url>`): sends the same split to a deployed `/ask` and
   computes the same metrics, so the deployed service is measured with the questions and the judge of the
   offline eval. Results: `evals/results/live__test.json` and `.jsonl`.
7. **Report** (`evals/report.py`): builds `evals/RESULTS.md` from the result files only. A configuration
   without a result file is listed as "not run", never filled in by hand.

## Run it locally

Python 3.12+ (developed on 3.13, CI runs 3.12) and [uv](https://github.com/astral-sh/uv).

```bash
make setup            # venv + pinned dependencies
make index            # fetch the docs at the pinned commit, chunk, embed, build BM25 (a few minutes)
make test lint        # unit tests use fakes: no network, no model download
make retrieval-eval   # retrieval metrics on the test split, no LLM needed
make smoke-gate       # the CI release gate on the committed fixture

cp .env.example .env  # set LLM_API_KEY and LLM_BASE_URL (any OpenAI-compatible endpoint)
make ask Q="How does a liveness probe differ from a readiness probe?"
make serve            # FastAPI: POST /ask, GET /health on port 7860
make eval CONFIG=hybrid_rerank__gpt-oss-20b && make report
```

`requirements.txt` pins the top-level dependencies; `requirements.lock.txt` is the full resolved set of the
development environment.

## Live deployment (Cloudflare Worker)

Code: [deploy/cloudflare](deploy/cloudflare) (TypeScript, no runtime dependencies), bundled into the single
ES module `deploy/cloudflare/dist-worker.js`.

| Endpoint | Purpose |
|---|---|
| `GET /` | single-page UI (inline HTML): answer, citations linking to kubernetes.io, decision badge, layer timings |
| `GET /health` | ingested chunk count, models, gate thresholds, limits |
| `POST /ask` | `{"question": "..."}` -> the same JSON shape as the Python pipeline |
| `POST /admin/schema` | creates the D1 tables (`chunks`, FTS5 `chunks_fts`, `rate_limits`, `meta`) |
| `POST /admin/ingest?part=N` | loads `deploy/data/chunks-NNN.jsonl` from this repository into D1, idempotent |
| `POST /admin/embed` | debug: returns the Workers AI vector for a text, to compare with the local model |

Admin endpoints need `Authorization: Bearer $ADMIN_TOKEN`. Bindings: `AI` (Workers AI) and `DB` (D1).
Secrets: `LLM_API_KEY`, `LLM_BASE_URL`, `ADMIN_TOKEN`, optional `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`,
`LANGFUSE_HOST`. Reference configuration: [wrangler.toml](deploy/cloudflare/wrangler.toml).

### How it was deployed (2026-11-29)

1. The repository was pushed first: the Worker reads `deploy/data/*` (chunk parts, int8 vectors, id list)
   from `raw.githubusercontent.com` at the `main` branch.
2. The committed bundle `dist-worker.js` was uploaded as one ES module through the Cloudflare API, with the
   `AI` and `DB` bindings and the secrets. `npx wrangler deploy` with the reference `wrangler.toml` is the
   equivalent route; it was not the one used here.
3. `POST /admin/schema`, then `POST /admin/ingest?part=0` ... `part=68` (69 parts).
4. `GET /health` reported `n_chunks: 6807`, the number of chunks the local ingest produces.

```bash
python scripts/export_for_worker.py           # deploy/data: 69 chunk parts, emb-int8.bin, ids.json
python scripts/gen_worker_constants.py        # prompts and prices for the Worker, from the Python source
cd deploy/cloudflare && npm ci && npm test && npm run build
# upload dist-worker.js (Cloudflare API or `npx wrangler deploy`), then:
URL=https://rag-eval-demo.paramicelia-rag.workers.dev
curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" $URL/admin/schema
for i in $(seq 0 68); do curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" "$URL/admin/ingest?part=$i"; done
curl $URL/health
```

`/health` of the live Worker on 2026-11-29 (formatted):

```json
{"status": "ok",
 "index": {"n_chunks": 6807, "vectors_loaded": true, "vectors": {"n": 6807, "dim": 384}},
 "retrieval_mode": "hybrid_rerank",
 "embedding_model": "@cf/baai/bge-small-en-v1.5", "reranker_model": "@cf/baai/bge-reranker-base",
 "generator_model": "openai/gpt-oss-20b", "judge_model": "meta-llama/llama-3.3-70b-instruct",
 "gate_min_rerank": 0.2, "min_confidence": 0.5,
 "limits": {"per_ip_per_hour": 20, "global_per_day": 300},
 "llm_configured": true, "tracing": {"langfuse": false}}
```

### Checked on the live Worker

- **Embedding parity.** The Workers AI query embedding (CLS pooling plus the bge query prefix) was compared
  with local sentence-transformers `bge-small-en-v1.5` using the same prefix: cosine 1.0000 on 3 test
  strings. A spot check, not an eval, but it rules out a pooling or prefix mismatch between the index
  (built locally) and the live queries.
- **Reranker scores.** Live `bge-reranker-base` scores look like probabilities: 0.88 to 1.0 for in-domain
  hits. In the live eval the 0.2 retrieval gate stopped 1 of the 98 questions that reached retrieval (an
  unanswerable one).
- **Smoke questions.** "What are the phases of a Pod lifecycle?" returns an answer that cites the
  pod-lifecycle pages; "How do I bake banana bread?" is refused as `out_of_domain`.
- **The eval set.** 108 test questions through the public endpoint, see the "live Worker" column above.

### Free plan and rate limits

Everything runs on the Cloudflare Workers free plan: the Worker, Workers AI (query embedding and reranker)
and D1. The limit the design is built around is **10 ms of CPU time per request**: a request does almost no
CPU work in the isolate (an int8 scan of 2.6 MB plus JSON handling) and waits on I/O for everything else.
The daily request, Workers AI and D1 quotas of the free plan change over time; the current values are in the
Cloudflare docs for [Workers](https://developers.cloudflare.com/workers/platform/limits/),
[Workers AI](https://developers.cloudflare.com/workers-ai/platform/pricing/) and
[D1](https://developers.cloudflare.com/d1/platform/limits/). Per answered question the Worker makes 2
Workers AI calls (embedding, rerank of up to 30 candidates), a handful of D1 statements (rate-limit upsert,
FTS5 query, chunk fetch) and 3 LLM calls (more when a call is retried).

The public endpoint is rate limited in D1, which also caps what the demo can consume per day:

- 20 questions per IP per hour and 300 questions per day in total (UTC day); over the limit `/ask` answers
  `429` with `Retry-After`.
- Counted with an atomic upsert. IPv6 clients are counted per /64 prefix, so rotating addresses inside one
  network does not multiply the allowance. IPs are stored only as a truncated SHA-256.
- If the counter is unavailable the Worker fails closed (`503`) instead of calling the LLM unmetered.
- Requests with the admin token skip the limits (this is how the live eval ran).

### Design notes

- **Dense retrieval without a vector database.** `emb-int8.bin` is row-major int8, 6,807 x 384, quantized
  with one global scale (127 / max |x|, stored in `ids.json`). The Worker fetches it once per isolate, keeps
  an `Int8Array` view and scores `dot(query, row) / scale`.
- **Faithful port.** `deploy/cloudflare/src/constants.ts` is generated from `src/pipeline.py` and
  `src/config.py`; a Python test fails when it is stale. Layer order, decisions, reasons and JSON keys are
  covered by Worker unit tests.
- **Retrieval gate.** `GATE_MIN_RERANK` is 0.2 for `@cf/baai/bge-reranker-base`. This value is **not
  tuned**: the evaluated 0.52 belongs to a different reranker. 0.2 is deliberately low, so the gate only
  stops clearly unrelated retrievals and the generator's abstention plus the grounding judge do the rest.

## Observability

![A trace of one question in Arize Phoenix: root span rag.ask with child spans ood, retrieval, generation and grounding](docs/img/traces.png)

- **Python pipeline**: `src/tracing.py` creates one root span `rag.ask` and a child span per layer (`ood`,
  `retrieval`, `generation`, `grounding`) with model, token counts, estimated cost, gate score, decision and
  reason. It is a strict no-op unless an exporter is configured:
  `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:6006` sends OTLP/HTTP to any collector. Question and answer
  text are left out of spans unless `TRACE_CONTENT=1`.
- **Verified with Arize Phoenix.** A local Phoenix instance received the spans of a `python -m src.cli` run;
  the screenshot above shows that trace: `rag.ask` (10 s) with `ood`, `retrieval`, `generation` and
  `grounding` under it, and the `generation` span with `llm.model`, `llm.prompt_tokens`,
  `llm.completion_tokens` and `llm.cost_usd_est`. The spans carry this project's own attribute names;
  Phoenix lists the span kind as "unknown" and a total cost of $0 for them. Phoenix is not a dependency of
  this repository.
- **Langfuse: implemented, not exercised.** With `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and
  `LANGFUSE_HOST` set, the Python pipeline also exports to Langfuse's OTLP endpoint and the Worker posts a
  trace to Langfuse's ingestion API. Neither path has ever been run against a Langfuse instance (no account
  was used for this project); the live Worker runs without it (`"tracing": {"langfuse": false}` in
  `/health`).
- **Worker**: one JSON log line per request (decision, reason, per-layer timings, tokens, estimated cost,
  gate score, hashed IP; no question text unless `LOG_QUESTIONS=1`), visible in Cloudflare Workers Logs
  (observability is enabled on the deployed Worker).
- Every `/ask` response carries `timings_ms`, `usage` and `cost_estimate`, so the UI shows the same data.
  On Workers the timings of CPU-only steps read 0 ms, see
  [where the time goes](#live-worker-where-the-time-goes).

The span structure is also covered by unit tests with an in-memory exporter.

## CI and the release gate

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push to `main` and on every pull request:

- `python` job (3.12): `ruff`, `pytest` (fakes only), then the **retrieval smoke gate**: it indexes a
  committed fixture (447 chunks from 50 pages, 20 fixed questions) with the real embedding model and fails
  the build if hybrid recall@5 is below 0.90 (`make smoke-gate` on a laptop gives 1.00, a local figure that
  is not stored in the repository; CI recomputes it on every run). No LLM and no secrets.
- `worker` job (Node 24): 37 Worker unit and handler tests, bundle build, and a byte-for-byte check that the
  committed `dist-worker.js` (the file that is uploaded to Cloudflare) matches the source.

First run on GitHub: [run 46236901111](https://github.com/paramicelia/rag-eval-demo/actions/runs/46236901111),
green on commit `e27e944`. The badge at the top shows the state of the latest run.

What is a gate and what is not: the retrieval smoke gate blocks a merge that breaks retrieval on the
fixture. The LLM-based evals (`make eval`, `evals.live_eval`) need an LLM endpoint and are run manually
before a release; they are not part of CI.

## Limitations

- **Synthetic questions.** An LLM wrote each in-domain question while looking at its gold passage, so the
  questions share vocabulary with the passage. Retrieval, BM25 in particular, looks better here than it
  would on real user questions.
- **LLM judge, not human labels.** Correctness and grounding are verdicts of `llama-3.3-70b`. The grounding
  judge is the same call that gates the pipeline, so the grounding rate is not an independent measurement.
- **No human review.** 30 questions were spot-checked by the AI coding agent, not by a person; 3 of the 30
  had an issue (95% interval for the share of flawed items in the whole set: roughly 2% to 27%).
- **The live stack is not the stack the configurations were compared on.** Live reranker:
  `@cf/baai/bge-reranker-base`; local reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`. Live BM25: SQLite
  FTS5 with a porter tokenizer; local BM25: `bm25s`. A local config with `bge-reranker-base` has not been
  run, so the effect of each swapped component is not isolated. Query-embedding parity rests on 3 strings.
- **The live eval is a single run.** One pass over 108 questions on one day, from one location, sent
  sequentially with the admin token. It says nothing about behaviour under concurrent load or under the
  public rate limits, and its latency is a round trip from Spain, not a server-side or global figure.
- **Untuned thresholds.** `MIN_CONFIDENCE` (0.5) and the out-of-domain prompt are defaults that were never
  tuned; the `gpt-oss-120b` over-refusal is a direct consequence. The live retrieval gate (0.2) is a guess
  that stopped only 1 question in the live eval. The tuned local gates sit exactly on the lowest dev score,
  so a real question just below the line is refused.
- **Known ingest bugs, not fixed.** The markdown cleanup removes square brackets inside inline code (it
  damages some jsonpath examples), and raw HTML `<label>` tags survive on the metrics reference page.
  Fixing them changes chunk ids and invalidates the eval set, so it needs a full regeneration.
- **Small test split.** One question is about one percentage point; differences of a few points are noise.
  The no-answer set (11 test questions) is small and easy.
- **Flat-subscription LLM endpoint.** The evals and the demo call a flat-rate OpenAI-compatible endpoint.
  Cost figures are estimates at Cloudflare Workers AI list prices (checked 2026-11-29), not money spent,
  and local latency was measured with 4 parallel questions against a shared endpoint; it is not a load test.
- **CPU time on Cloudflare was not measured.** The scan benchmark is from a laptop with a warmed-up JIT,
  and the Worker's own timer cannot see CPU-only work. The first request of a new isolate also downloads
  2.6 MB of vectors and parses the id list, and may exceed the 10 ms CPU budget of the free plan. All 108
  live-eval questions ended with a valid response, but the eval client retries failed requests and does not
  record the retries, and CPU time per request was not read from Workers Logs.
- **Corpus files come from GitHub.** A new isolate fetches the vector file from raw.githubusercontent.com;
  the edge cache is best effort and its behaviour on the deployed Worker was not verified. If GitHub
  throttles the request, `/ask` answers 503 until it succeeds. A production setup would serve these two
  files from R2, KV or static assets.
- **Reranker score scale is detected, not pinned.** By default the Worker applies a sigmoid only when a
  score falls outside [0, 1]. The live scores were observed to be probabilities, so `RERANK_SCORE_KIND=prob`
  is the right explicit setting; the code default is still `auto`.
- **Automated Worker tests run off-platform.** The 37 unit and handler tests run in Node with fake D1 and
  Workers AI bindings. On-platform evidence is the deployment itself, the manual checks listed above and
  one live eval run; there is no automated test against the deployed Worker, no alerting, and usage of the
  free-plan quotas (Workers AI, D1 rows read) was not measured.
- **Langfuse was never exercised**, neither from Python nor from the Worker. The only tracing backend that
  received real spans is a local Arize Phoenix, from the Python CLI.

## Repository layout

```
src/                 ingest, index, retriever, LLM client, pipeline, API, tracing
evals/               question generation, retrieval / end-to-end / live evals, report, results, CI fixture
deploy/cloudflare/   Worker source, tests, benchmark, bundled dist-worker.js
deploy/data/         exported chunk parts and int8 vectors used by the Worker
docs/img/            screenshots used in this README
scripts/             corpus fetch, Worker export, generated constants, CI fixture
tests/               unit tests (fake embedder, fake LLM, mock transports)
```

## License and attribution

Code: MIT, see [LICENSE](LICENSE). Author: Danilo Polishchuk.

The corpus, the files in `deploy/data/` and `evals/fixtures/` contain text from the Kubernetes documentation,
(c) The Kubernetes Authors, licensed under CC BY 4.0. Source commit, changes and attribution:
[DATA_LICENSE.md](DATA_LICENSE.md).
