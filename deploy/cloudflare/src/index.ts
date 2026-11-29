// Cloudflare Worker entry: UI, /health, /ask, /admin/*.
//
// Live retrieval stack (differs from the evaluated local stack, see README "Limitations"):
//   query embedding  Workers AI @cf/baai/bge-small-en-v1.5 (pooling: cls)
//   dense            brute-force scan over int8-quantized corpus vectors held in isolate memory
//   lexical          D1 FTS5 bm25()
//   fusion           reciprocal rank fusion, top 30 candidates
//   rerank           Workers AI @cf/baai/bge-reranker-base
// then the same guardrail pipeline as src/pipeline.py (pipeline.ts).

import { DEFAULTS, QUERY_PREFIX } from "./constants.ts";
import {
  ftsQuery, fusedOrder, intEnv, l2normalize, LLMError, parseJson, rateKeys, rateLimitSubject, rerankText, rerankToProb, roundTo,
  rrfFuse, scanTopK, validateQuestion,
} from "./logic.ts";
import type { Chunk } from "./logic.ts";
import { ask } from "./pipeline.ts";
import type { AskResult, Hit, LLMResult, PipelineConfig, RetrievalResult, SpanRecord } from "./pipeline.ts";
import { UI_HTML } from "./ui.ts";

const EMBEDDING_MODEL = "@cf/baai/bge-small-en-v1.5";
const RERANKER_MODEL = "@cf/baai/bge-reranker-base";
const DEFAULT_DATA_BASE_URL = "https://raw.githubusercontent.com/paramicelia/rag-eval-demo/main/deploy/data";
// NOT tuned: the evaluated threshold (0.52) belongs to a different reranker (ms-marco-MiniLM-L-6-v2).
// 0.2 is a deliberately low default so that this gate only stops clearly unrelated retrievals and the
// generator's abstention plus the grounding judge stay the main guards. Override with GATE_MIN_RERANK.
const DEFAULT_GATE_MIN_RERANK = 0.2;
const DEFAULT_RATE_PER_IP_PER_HOUR = 20;
const DEFAULT_RATE_GLOBAL_PER_DAY = 300;
const LLM_MAX_ATTEMPTS = 3;
const LLM_TIMEOUT_MS = 45_000;
const MAX_BODY_CHARS = 4096;
const RETRY_STATUS = new Set([408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529]);

interface D1Stmt {
  bind(...values: unknown[]): D1Stmt;
  first<T = Record<string, unknown>>(): Promise<T | null>;
  all<T = Record<string, unknown>>(): Promise<{ results: T[] }>;
  run(): Promise<unknown>;
}
interface D1 {
  prepare(sql: string): D1Stmt;
  batch(statements: D1Stmt[]): Promise<unknown[]>;
}
export interface Env {
  // deno-lint-ignore no-explicit-any
  AI: { run(model: string, input: unknown): Promise<any> };
  DB: D1;
  LLM_API_KEY?: string;
  LLM_BASE_URL?: string;
  ADMIN_TOKEN?: string;
  LANGFUSE_PUBLIC_KEY?: string;
  LANGFUSE_SECRET_KEY?: string;
  LANGFUSE_HOST?: string;
  GENERATOR_MODEL?: string;
  JUDGE_MODEL?: string;
  GATE_MIN_RERANK?: string;
  RERANK_SCORE_KIND?: string;
  MIN_CONFIDENCE?: string;
  RATE_PER_IP_PER_HOUR?: string;
  RATE_GLOBAL_PER_DAY?: string;
  DATA_BASE_URL?: string;
  LOG_QUESTIONS?: string;
  IP_HASH_SALT?: string;
}
interface Ctx {
  waitUntil(p: Promise<unknown>): void;
}
type Log = Record<string, unknown>;

class RetrievalError extends Error {}

const SCHEMA = [
  "CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, doc_path TEXT NOT NULL, title TEXT NOT NULL, " +
    "section TEXT NOT NULL DEFAULT '', url TEXT NOT NULL, text TEXT NOT NULL)",
  "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(id UNINDEXED, title, section, text, " +
    "tokenize = 'porter unicode61')",
  "CREATE TABLE IF NOT EXISTS rate_limits (key TEXT PRIMARY KEY, count INTEGER NOT NULL, expires_at INTEGER NOT NULL)",
  "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
];

function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", ...headers },
  });
}

async function sha256(s: string): Promise<Uint8Array> {
  return new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(s)));
}

function hex(bytes: Uint8Array): string {
  return [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Bearer ADMIN_TOKEN check; both sides are hashed first so the comparison is constant time. */
async function isAdmin(request: Request, env: Env): Promise<boolean> {
  if (!env.ADMIN_TOKEN) return false;
  const header = request.headers.get("authorization") ?? "";
  if (!header.startsWith("Bearer ")) return false;
  const [a, b] = await Promise.all([sha256(header.slice(7)), sha256(env.ADMIN_TOKEN)]);
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
  return diff === 0;
}

// ---- corpus vectors: fetched once per isolate, kept as a zero-copy Int8Array view ---------------

interface Vectors {
  m: Int8Array;
  ids: string[];
  n: number;
  dim: number;
  scale: number;
}
let vectorsPromise: Promise<Vectors> | null = null;
let vectors: Vectors | null = null;
const VECTORS_TIMEOUT_MS = 10_000;
let vectorsInfo: { n: number; dim: number } | null = null;

function dataBase(env: Env): string {
  return (env.DATA_BASE_URL || DEFAULT_DATA_BASE_URL).replace(/\/+$/, "");
}

/** Origin fetch with a best-effort edge cache (Cache API); any cache failure falls back to the origin. */
async function cachedFetch(url: string, ctx: Ctx): Promise<Response> {
  // deno-lint-ignore no-explicit-any
  const cache: any = typeof caches !== "undefined" ? (caches as any).default : undefined;
  if (cache) {
    try {
      const hit = await cache.match(url);
      if (hit) return hit;
    } catch { /* best effort */ }
  }
  const r = await fetch(url);
  if (!r.ok) throw new RetrievalError(`data fetch failed: HTTP ${r.status}`);
  if (cache) {
    try {
      const copy = new Response(r.clone().body, { headers: { "cache-control": "public, max-age=3600" } });
      ctx.waitUntil(cache.put(url, copy).catch(() => {}));
    } catch { /* best effort */ }
  }
  return r;
}

function loadVectors(env: Env, ctx: Ctx): Promise<Vectors> {
  if (!vectorsPromise) {
    const load = (async (): Promise<Vectors> => {
      const base = dataBase(env);
      const [binRes, idsRes] = await Promise.all([
        cachedFetch(`${base}/emb-int8.bin`, ctx), cachedFetch(`${base}/ids.json`, ctx),
      ]);
      const [buf, meta] = await Promise.all([binRes.arrayBuffer(), idsRes.json() as Promise<Record<string, unknown>>]);
      const ids = meta.ids as string[];
      const n = Number(meta.n), dim = Number(meta.dim), scale = Number(meta.scale);
      if (!Array.isArray(ids) || ids.length !== n || !(scale > 0) || buf.byteLength !== n * dim) {
        throw new RetrievalError("corpus vectors and ids.json do not match");
      }
      vectorsInfo = { n, dim };
      return { m: new Int8Array(buf), ids, n, dim, scale };
    })();
    const self: Promise<Vectors> = load.catch((e) => {
      if (vectorsPromise === self) vectorsPromise = null; // let the next request retry (never clear a newer load)
      throw e;
    });
    vectorsPromise = self;
    // keep the download alive even if the client that triggered it disconnects
    ctx.waitUntil(self.catch(() => {}));
  }
  return vectorsPromise;
}

async function getVectors(env: Env, ctx: Ctx): Promise<Vectors> {
  if (vectors) return vectors;
  const p = loadVectors(env, ctx);
  p.then((v) => { vectors = v; }, () => {}); // no unhandled rejection; remember the resolved value
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      if (vectorsPromise === p) vectorsPromise = null;
      reject(new RetrievalError("corpus vectors load timed out"));
    }, VECTORS_TIMEOUT_MS);
  });
  try {
    return await Promise.race([p, timeout]);
  } finally {
    clearTimeout(timer);
  }
}

async function embedQuery(env: Env, text: string, isQuery: boolean): Promise<number[]> {
  const out = await env.AI.run(EMBEDDING_MODEL, { text: [(isQuery ? QUERY_PREFIX : "") + text], pooling: "cls" });
  const v = out?.data?.[0];
  if (!Array.isArray(v) || v.length === 0) throw new RetrievalError("embedding model returned no vector");
  return v;
}

// ---- retrieval ----------------------------------------------------------------------------------

async function retrieve(env: Env, ctx: Ctx, question: string, k: number): Promise<RetrievalResult> {
  const mode = "hybrid_rerank";
  const gateThreshold = intEnv(env.GATE_MIN_RERANK, DEFAULT_GATE_MIN_RERANK);
  const candK = Math.max(DEFAULTS.candidate_k, k);
  const timings: Record<string, number> = {};
  // Date.now() only advances across I/O inside a Worker, so pure-CPU steps (the scan) read as ~0 ms here;
  // the scan cost is measured offline by bench/scan-bench.mjs.
  let t = Date.now();
  const [vec, raw] = await Promise.all([getVectors(env, ctx), embedQuery(env, question, true)]);
  if (raw.length !== vec.dim) throw new RetrievalError("embedding dimension mismatch");
  timings.embed = Date.now() - t;

  t = Date.now();
  const top = scanTopK(vec.m, vec.n, vec.dim, l2normalize(raw), candK);
  const denseIds = top.rows.map((r) => vec.ids[r]);
  const denseScore = new Map(top.rows.map((r, i) => [vec.ids[r], top.scores[i] / vec.scale]));
  timings.dense = Date.now() - t;

  t = Date.now();
  const bm25Ids: string[] = [];
  const bm25Score = new Map<string, number>();
  const match = ftsQuery(question);
  if (match) {
    const { results } = await env.DB
      .prepare("SELECT id, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ?1 ORDER BY s LIMIT ?2")
      .bind(match, candK).all<{ id: string; s: number }>();
    for (const row of results) {
      bm25Ids.push(row.id);
      bm25Score.set(row.id, -row.s); // FTS5 bm25() is "more negative = better"
    }
  }
  timings.bm25 = Date.now() - t;

  const fused = rrfFuse([denseIds, bm25Ids], DEFAULTS.rrf_k);
  const cands = fusedOrder(fused).slice(0, candK);
  const empty = { hits: [], mode, gate_score: 0, gate_threshold: gateThreshold, timings_ms: timings };
  if (cands.length === 0) return empty;

  t = Date.now();
  const { results: rows } = await env.DB
    .prepare("SELECT id, doc_path, title, section, url, text FROM chunks WHERE id IN (SELECT value FROM json_each(?1))")
    .bind(JSON.stringify(cands)).all<Chunk>();
  const byId = new Map(rows.map((r) => [r.id, r]));
  const present = cands.filter((id) => byId.has(id));
  timings.fetch = Date.now() - t;
  if (present.length === 0) return empty; // chunks not ingested yet

  t = Date.now();
  const rr = await env.AI.run(RERANKER_MODEL, {
    query: question, contexts: present.map((id) => ({ text: rerankText(byId.get(id)!, DEFAULTS.max_passage_words) })), top_k: present.length,
  });
  const rawScores: number[] = new Array(present.length).fill(NaN);
  for (const item of rr?.response ?? []) {
    if (Number.isInteger(item?.id) && item.id >= 0 && item.id < present.length) rawScores[item.id] = Number(item.score);
  }
  if (rawScores.some((s) => !Number.isFinite(s))) throw new RetrievalError("reranker returned incomplete scores");
  const kind = env.RERANK_SCORE_KIND === "prob" || env.RERANK_SCORE_KIND === "logit" ? env.RERANK_SCORE_KIND : "auto";
  const probs = rerankToProb(rawScores, kind);
  const ranked = present
    .map((id, i) => ({ id, p: probs[i] }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    .slice(0, k);
  timings.rerank = Date.now() - t;

  const hits: Hit[] = ranked.map(({ id, p }) => {
    const c = byId.get(id)!;
    return {
      chunk_id: c.id, doc_id: c.doc_path, url: c.url, title: c.title, section: c.section ?? "", text: c.text,
      score: p, dense_score: denseScore.has(id) ? roundTo(denseScore.get(id)!, 4) : null,
      bm25_score: bm25Score.get(id) ?? null, rrf_score: fused.get(id) ?? null, rerank_score: p,
    };
  });
  return { hits, mode, gate_score: hits[0]?.rerank_score ?? 0, gate_threshold: gateThreshold, timings_ms: timings };
}

// ---- LLM (OpenAI-compatible chat completions) ---------------------------------------------------

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** One chat completion with retries. The API key only ever goes into the Authorization header. */
async function chat(env: Env, model: string, system: string, user: string, maxTokens: number): Promise<LLMResult> {
  const url = `${(env.LLM_BASE_URL ?? "").replace(/\/+$/, "")}/chat/completions`;
  const body = JSON.stringify({
    model,
    messages: [{ role: "system", content: system }, { role: "user", content: user }],
    temperature: 0,
    max_tokens: maxTokens,
    response_format: { type: "json_object" },
  });
  let last = "no attempt made";
  for (let attempt = 0; attempt < LLM_MAX_ATTEMPTS; attempt++) {
    if (attempt > 0) await sleep(Math.min(4000, 500 * 2 ** attempt + Math.random() * 250));
    const t0 = Date.now();
    let r: Response;
    try {
      r = await fetch(url, {
        method: "POST",
        headers: { authorization: `Bearer ${env.LLM_API_KEY}`, "content-type": "application/json" },
        body,
        signal: AbortSignal.timeout(LLM_TIMEOUT_MS),
      });
    } catch {
      last = "network error";
      continue;
    }
    if (r.status === 200) {
      // deno-lint-ignore no-explicit-any
      const data: any = await r.json().catch(() => null);
      const text: string = data?.choices?.[0]?.message?.content ?? "";
      if (typeof text === "string" && text.trim()) {
        return {
          text, model,
          prompt_tokens: Math.trunc(Number(data?.usage?.prompt_tokens) || 0),
          completion_tokens: Math.trunc(Number(data?.usage?.completion_tokens) || 0),
          latency_ms: Date.now() - t0,
        };
      }
      last = "empty completion";
    } else {
      await r.body?.cancel().catch(() => {});
      if (!RETRY_STATUS.has(r.status)) throw new LLMError(`LLM request failed: HTTP ${r.status}`);
      last = `HTTP ${r.status}`;
    }
  }
  throw new LLMError(`LLM request failed after ${LLM_MAX_ATTEMPTS} attempts (${last})`);
}

/** Chat + JSON parsing; an unparseable completion is retried once (as in src/llm.py chat_json). */
async function chatJson(env: Env, model: string, system: string, user: string, maxTokens: number) {
  let res = await chat(env, model, system, user, maxTokens);
  try {
    return { data: parseJson(res.text), res };
  } catch (e) {
    if (!(e instanceof LLMError)) throw e;
  }
  res = await chat(env, model, system, user, maxTokens);
  return { data: parseJson(res.text), res };
}

// ---- rate limiting (D1 counters) ----------------------------------------------------------------

async function bump(env: Env, key: string, expiresAt: number): Promise<number> {
  const row = await env.DB
    .prepare("INSERT INTO rate_limits (key, count, expires_at) VALUES (?1, 1, ?2) " +
      "ON CONFLICT(key) DO UPDATE SET count = count + 1 RETURNING count")
    .bind(key, expiresAt).first<{ count: number }>();
  if (!row || typeof row.count !== "number") throw new Error("rate limit counter unavailable");
  return row.count;
}

/** null = allowed. Per-IP per hour first, so a blocked client does not eat the global daily budget. */
async function rateLimit(env: Env, ctx: Ctx, ipHash: string): Promise<Response | null> {
  const now = Date.now();
  const keys = rateKeys(ipHash, now);
  const perIp = intEnv(env.RATE_PER_IP_PER_HOUR, DEFAULT_RATE_PER_IP_PER_HOUR);
  const globalCap = intEnv(env.RATE_GLOBAL_PER_DAY, DEFAULT_RATE_GLOBAL_PER_DAY);
  try {
    if ((await bump(env, keys.ip.key, keys.ip.expiresAt)) > perIp) {
      return json({ detail: "rate limit: too many questions from this address, try again later" }, 429,
        { "retry-after": String(keys.ip.retryAfter) });
    }
    if ((await bump(env, keys.global.key, keys.global.expiresAt)) > globalCap) {
      return json({ detail: "the demo reached its daily question cap, try again tomorrow (UTC)" }, 429,
        { "retry-after": String(keys.global.retryAfter) });
    }
  } catch {
    return json({ detail: "rate limiter unavailable" }, 503); // fail closed: never call the LLM unmetered
  }
  if (Math.random() < 0.02) {
    ctx.waitUntil(env.DB.prepare("DELETE FROM rate_limits WHERE expires_at < ?1")
      .bind(Math.floor(now / 1000)).run().catch(() => {}));
  }
  return null;
}

// ---- optional Langfuse (public ingestion API); no-op without keys --------------------------------

async function sendLangfuse(env: Env, traceId: string, startedMs: number, result: AskResult, spans: SpanRecord[]) {
  if (!(env.LANGFUSE_PUBLIC_KEY && env.LANGFUSE_SECRET_KEY && env.LANGFUSE_HOST)) return;
  const iso = (ms: number) => new Date(ms).toISOString();
  const withContent = env.LOG_QUESTIONS === "1";
  const batch: unknown[] = [{
    id: crypto.randomUUID(), type: "trace-create", timestamp: iso(Date.now()),
    body: {
      id: traceId, name: "rag.ask", timestamp: iso(startedMs), tags: ["cloudflare-worker"],
      metadata: {
        decision: result.decision, reason: result.reason, timings_ms: result.timings_ms,
        cost_usd_est: result.cost_estimate?.usd, gate_score: result.retrieval?.gate_score ?? null,
      },
      ...(withContent ? { input: result.question, output: result.answer } : {}),
    },
  }];
  for (const s of spans) {
    const u = result.usage?.by_layer?.[s.name];
    const id = crypto.randomUUID();
    batch.push({
      id: crypto.randomUUID(), type: u ? "generation-create" : "span-create", timestamp: iso(s.end_ms),
      body: {
        id, traceId, name: s.name, startTime: iso(s.start_ms), endTime: iso(s.end_ms),
        ...(u ? { model: u.model, usage: { input: u.prompt_tokens, output: u.completion_tokens, unit: "TOKENS" } } : {}),
      },
    });
  }
  try {
    const r = await fetch(`${env.LANGFUSE_HOST.replace(/\/+$/, "")}/api/public/ingestion`, {
      method: "POST",
      headers: {
        authorization: "Basic " + btoa(`${env.LANGFUSE_PUBLIC_KEY}:${env.LANGFUSE_SECRET_KEY}`),
        "content-type": "application/json",
      },
      body: JSON.stringify({ batch }),
    });
    await r.body?.cancel().catch(() => {});
  } catch { /* tracing must never break a request */ }
}

// ---- handlers -----------------------------------------------------------------------------------

function pipelineConfig(env: Env): PipelineConfig {
  return {
    retrieval_mode: "hybrid_rerank",
    generator_model: env.GENERATOR_MODEL || DEFAULTS.generator_model,
    judge_model: env.JUDGE_MODEL || DEFAULTS.judge_model,
    top_k: DEFAULTS.top_k,
    min_confidence: intEnv(env.MIN_CONFIDENCE, DEFAULTS.min_confidence),
    check_ood: true,
    check_grounding: true,
    max_passage_words: DEFAULTS.max_passage_words,
    ood_max_tokens: DEFAULTS.ood_max_tokens,
    generation_max_tokens: DEFAULTS.generation_max_tokens,
    grounding_max_tokens: DEFAULTS.grounding_max_tokens,
  };
}

async function handleAsk(request: Request, env: Env, ctx: Ctx, log: Log): Promise<Response> {
  const declared = Number(request.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > MAX_BODY_CHARS) return json({ detail: "request body too large" }, 413);
  const rawBody = await request.text();
  if (rawBody.length > MAX_BODY_CHARS) return json({ detail: "request body too large" }, 413);
  let body: unknown;
  try {
    body = JSON.parse(rawBody);
  } catch {
    return json({ detail: "body must be JSON: {\"question\": \"...\"}" }, 400);
  }
  const v = validateQuestion(body);
  if (!v.ok) return json({ detail: v.detail }, 422);
  if (!env.LLM_API_KEY || !env.LLM_BASE_URL) return json({ detail: "LLM endpoint is not configured" }, 503);

  const ip = request.headers.get("cf-connecting-ip") ?? "unknown";
  const ipHash = hex(await sha256(`${rateLimitSubject(ip)}|${env.IP_HASH_SALT ?? ""}`)).slice(0, 16);
  log.ip_hash = ipHash;
  log.q_chars = v.question.length;
  if (env.LOG_QUESTIONS === "1") log.question = v.question;

  // the operator's eval run (evals/live_eval.py with the admin token) is exempt from the public limits
  const admin = await isAdmin(request, env);
  log.admin = admin;
  if (!admin) {
    const limited = await rateLimit(env, ctx, ipHash);
    if (limited) return limited;
  }

  const spans: SpanRecord[] = [];
  const started = Date.now();
  let result: AskResult;
  try {
    result = await ask(v.question, pipelineConfig(env), {
      chatJson: (model, system, user, maxTokens) => chatJson(env, model, system, user, maxTokens),
      retrieve: (question, k) => retrieve(env, ctx, question, k),
      now: () => Date.now(),
      onSpan: (s) => spans.push(s),
    });
  } catch (e) {
    // anything that is not an LLM failure comes from retrieval (Workers AI, D1 or the vector file)
    log.error = e instanceof Error ? e.message.slice(0, 200) : "unknown error";
    return json({ detail: "retrieval is temporarily unavailable" }, 503);
  }
  result.config.embedding_model = EMBEDDING_MODEL;
  result.config.reranker_model = RERANKER_MODEL;
  result.config.stack = "cloudflare-worker";

  log.decision = result.decision;
  log.reason = result.reason;
  log.timings_ms = result.timings_ms;
  log.prompt_tokens = result.usage.prompt_tokens;
  log.completion_tokens = result.usage.completion_tokens;
  log.cost_usd_est = result.cost_estimate.usd;
  log.gate_score = result.retrieval?.gate_score ?? null;
  log.n_citations = result.citations.length;
  log.confidence = result.confidence;
  if (result.error) log.error = result.error;

  const traceId = String(log.rid);
  ctx.waitUntil(sendLangfuse(env, traceId, started, result, spans));
  return json(result);
}

async function handleHealth(env: Env): Promise<Response> {
  let chunks: number | null = null;
  try {
    const row = await env.DB.prepare("SELECT value FROM meta WHERE key = 'chunks'").first<{ value: string }>();
    chunks = row ? Number(row.value) : null;
  } catch { /* schema not created yet */ }
  const cfg = pipelineConfig(env);
  return json({
    status: chunks ? "ok" : "not_ingested",
    index: { n_chunks: chunks, vectors_loaded: vectorsInfo !== null, vectors: vectorsInfo },
    retrieval_mode: cfg.retrieval_mode,
    embedding_model: EMBEDDING_MODEL,
    reranker_model: RERANKER_MODEL,
    generator_model: cfg.generator_model,
    judge_model: cfg.judge_model,
    gate_min_rerank: intEnv(env.GATE_MIN_RERANK, DEFAULT_GATE_MIN_RERANK),
    min_confidence: cfg.min_confidence,
    limits: {
      per_ip_per_hour: intEnv(env.RATE_PER_IP_PER_HOUR, DEFAULT_RATE_PER_IP_PER_HOUR),
      global_per_day: intEnv(env.RATE_GLOBAL_PER_DAY, DEFAULT_RATE_GLOBAL_PER_DAY),
    },
    llm_configured: Boolean(env.LLM_API_KEY && env.LLM_BASE_URL),
    tracing: { langfuse: Boolean(env.LANGFUSE_PUBLIC_KEY && env.LANGFUSE_SECRET_KEY && env.LANGFUSE_HOST) },
  });
}

async function handleAdmin(request: Request, env: Env, url: URL): Promise<Response> {
  if (!env.ADMIN_TOKEN) return json({ detail: "admin endpoints are disabled (ADMIN_TOKEN is not set)" }, 503);
  if (!(await isAdmin(request, env))) return json({ detail: "unauthorized" }, 401, { "www-authenticate": "Bearer" });
  if (request.method !== "POST") return json({ detail: "use POST" }, 405, { allow: "POST" });

  if (url.pathname === "/admin/schema") {
    await env.DB.batch(SCHEMA.map((sql) => env.DB.prepare(sql)));
    return json({ ok: true, statements: SCHEMA.length });
  }

  if (url.pathname === "/admin/ingest") {
    const partRaw = url.searchParams.get("part") ?? "";
    if (!/^\d{1,3}$/.test(partRaw)) return json({ detail: "part must be an integer 0-999" }, 422);
    const name = `chunks-${partRaw.padStart(3, "0")}.jsonl`;
    const r = await fetch(`${dataBase(env)}/${name}`);
    if (!r.ok) {
      await r.body?.cancel().catch(() => {});
      return json({ detail: `could not fetch ${name}`, upstream_status: r.status }, r.status === 404 ? 404 : 502);
    }
    const lines = (await r.text()).split("\n").filter((line) => line.trim() !== "");
    if (lines.length === 0) return json({ detail: `${name} is empty` }, 422);
    // The part goes to SQLite as ONE JSON array parameter and is unpacked there with json_each:
    // no per-row parsing in the Worker (CPU budget) and no bound-parameter limit. Idempotent.
    const payload = `[${lines.join(",")}]`;
    const ids = "(SELECT json_extract(value, '$.id') FROM json_each(?1))";
    await env.DB.batch([
      env.DB.prepare(
        "INSERT OR REPLACE INTO chunks (id, doc_path, title, section, url, text) " +
          "SELECT json_extract(value, '$.id'), json_extract(value, '$.doc_path'), json_extract(value, '$.title'), " +
          "coalesce(json_extract(value, '$.section'), ''), json_extract(value, '$.url'), json_extract(value, '$.text') " +
          "FROM json_each(?1)").bind(payload),
      env.DB.prepare(`DELETE FROM chunks_fts WHERE id IN ${ids}`).bind(payload),
      env.DB.prepare(
        "INSERT INTO chunks_fts (id, title, section, text) " +
          "SELECT json_extract(value, '$.id'), json_extract(value, '$.title'), " +
          "coalesce(json_extract(value, '$.section'), ''), json_extract(value, '$.text') FROM json_each(?1)").bind(payload),
      env.DB.prepare("INSERT OR REPLACE INTO meta (key, value) VALUES ('chunks', (SELECT COUNT(*) FROM chunks))"),
    ]);
    const total = await env.DB.prepare("SELECT value FROM meta WHERE key = 'chunks'").first<{ value: string }>();
    return json({ ok: true, part: Number(partRaw), file: name, rows: lines.length, total_chunks: Number(total?.value ?? 0) });
  }

  if (url.pathname === "/admin/embed") {
    // debug: compare the Workers AI vector with the local sentence-transformers one (cosine should be ~1)
    const body = await request.json().catch(() => null) as { text?: unknown; is_query?: unknown } | null;
    if (!body || typeof body.text !== "string" || !body.text.trim() || body.text.length > 4000) {
      return json({ detail: "body must be {\"text\": \"...\", \"is_query\": true|false}" }, 422);
    }
    const isQuery = body.is_query !== false;
    const vector = await embedQuery(env, body.text, isQuery);
    return json({
      model: EMBEDDING_MODEL, pooling: "cls", is_query: isQuery, query_prefix: isQuery ? QUERY_PREFIX : "",
      dim: vector.length, norm: Math.sqrt(vector.reduce((s, x) => s + x * x, 0)), vector,
    });
  }
  return json({ detail: "not found" }, 404);
}

const UI_HEADERS = {
  "content-type": "text/html; charset=utf-8",
  "cache-control": "public, max-age=300",
  "content-security-policy":
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; " +
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
  "x-content-type-options": "nosniff",
  "referrer-policy": "no-referrer",
};

export default {
  async fetch(request: Request, env: Env, ctx: Ctx): Promise<Response> {
    const t0 = Date.now();
    const url = new URL(request.url);
    const log: Log = {
      evt: "request", ts: new Date(t0).toISOString(), rid: crypto.randomUUID(),
      method: request.method, path: url.pathname,
      // deno-lint-ignore no-explicit-any
      colo: (request as any).cf?.colo ?? null,
    };
    let response: Response;
    try {
      if (url.pathname === "/" && (request.method === "GET" || request.method === "HEAD")) {
        response = new Response(request.method === "HEAD" ? null : UI_HTML, { headers: UI_HEADERS });
      } else if (url.pathname === "/health" && request.method === "GET") {
        response = await handleHealth(env);
      } else if (url.pathname === "/ask") {
        response = request.method === "POST"
          ? await handleAsk(request, env, ctx, log)
          : json({ detail: "use POST" }, 405, { allow: "POST" });
      } else if (url.pathname.startsWith("/admin/")) {
        response = await handleAdmin(request, env, url);
      } else {
        response = json({ detail: "not found" }, 404);
      }
    } catch (e) {
      log.error = e instanceof Error ? e.message.slice(0, 200) : "unknown error";
      response = json({ detail: "internal error" }, 500);
    }
    log.status = response.status;
    log.ms = Date.now() - t0;
    console.log(JSON.stringify(log)); // one structured line per request (Workers Logs)
    return response;
  },
};
