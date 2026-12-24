// Handler-level tests: the real fetch handler against fake bindings (D1, Workers AI) and a fake
// network (corpus vectors, LLM endpoint). No Cloudflare runtime, so this checks our code paths, not
// D1 / FTS5 / Workers AI behaviour.
import assert from "node:assert/strict";
import { test } from "node:test";

import { GEN_SYSTEM, GROUNDING_SYSTEM, OOD_SYSTEM } from "../src/constants.ts";
import worker from "../src/index.ts";

const CHUNKS = [
  { id: "concepts/workloads/pods#000", doc_path: "concepts/workloads/pods", title: "Pods", section: "", url: "https://kubernetes.io/docs/concepts/workloads/pods/", text: "Pods are the smallest deployable units of computing." },
  { id: "concepts/workloads/pods#001", doc_path: "concepts/workloads/pods", title: "Pods", section: "Using Pods", url: "https://kubernetes.io/docs/concepts/workloads/pods/#using-pods", text: "A Pod is a group of one or more containers." },
];
const API_KEY = "test-key-do-not-log";

interface Fake { env: Record<string, unknown>; sql: string[]; llmStatus: number; ood: boolean; fetched: string[] }

function setup(over: Record<string, unknown> = {}): Fake {
  const counters = new Map<string, number>();
  const fake: Fake = { env: {}, sql: [], llmStatus: 200, ood: false, fetched: [] };
  const stmt = (sql: string, args: unknown[] = []) => ({
    bind: (...a: unknown[]) => stmt(sql, a),
    async first() {
      fake.sql.push(sql);
      if (sql.startsWith("INSERT INTO rate_limits")) {
        const c = (counters.get(String(args[0])) ?? 0) + 1;
        counters.set(String(args[0]), c);
        return { count: c };
      }
      if (sql.includes("FROM meta")) return { value: String(CHUNKS.length) };
      return null;
    },
    async all() {
      fake.sql.push(sql);
      if (sql.includes("chunks_fts MATCH")) return { results: [{ id: CHUNKS[1].id, s: -3.2 }, { id: CHUNKS[0].id, s: -1.1 }] };
      if (sql.includes("FROM chunks WHERE id IN")) {
        const ids = JSON.parse(String(args[0]));
        return { results: CHUNKS.filter((c) => ids.includes(c.id)) };
      }
      return { results: [] };
    },
    async run() { fake.sql.push(sql); return {}; },
  });
  fake.env = {
    DB: { prepare: (sql: string) => stmt(sql), batch: async (s: unknown[]) => { fake.sql.push(`batch:${s.length}`); return s.map(() => ({})); } },
    AI: {
      async run(model: string, input: { contexts?: unknown[] }) {
        if (model.includes("bge-small")) return { data: [[0.5, 0.5, 0.5, 0.5]] };
        return { response: input.contexts!.map((_, i) => ({ id: i, score: i === 0 ? 3.0 : -4.0 })).reverse() };
      },
    },
    LLM_API_KEY: API_KEY, LLM_BASE_URL: "https://llm.test/v1/", ADMIN_TOKEN: "admin-secret",
    DATA_BASE_URL: "https://data.test/d", RATE_PER_IP_PER_HOUR: "2", ...over,
  };
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    fake.fetched.push(url);
    if (url === "https://data.test/d/emb-int8.bin") return new Response(new Int8Array([100, 100, 100, 100, -100, 0, 0, 0]));
    if (url === "https://data.test/d/ids.json") return Response.json({ n: 2, dim: 4, scale: 200, ids: CHUNKS.map((c) => c.id) });
    if (url === "https://data.test/d/chunks-000.jsonl") return new Response(CHUNKS.map((c) => JSON.stringify(c)).join("\n") + "\n");
    if (url.startsWith("https://data.test/")) return new Response("not found", { status: 404 });
    if (url === "https://llm.test/v1/chat/completions") {
      assert.equal(new Headers(init!.headers).get("authorization"), `Bearer ${API_KEY}`);
      if (fake.llmStatus !== 200) return new Response("nope", { status: fake.llmStatus });
      const body = JSON.parse(String(init!.body));
      const system = body.messages[0].content;
      const reply = system === OOD_SYSTEM ? { in_domain: !fake.ood }
        : system === GEN_SYSTEM ? { answerable: true, answer: "A Pod is the smallest deployable unit [1].", citations: [1], confidence: 0.9 }
        : system === GROUNDING_SYSTEM ? { verdict: "grounded", unsupported_claims: [] } : {};
      return Response.json({ choices: [{ message: { content: JSON.stringify(reply) } }], usage: { prompt_tokens: 120, completion_tokens: 15 } });
    }
    throw new Error(`unexpected fetch ${url}`);
  }) as typeof fetch;
  return fake;
}

const ctx = { waitUntil(_p: Promise<unknown>) {} };
const call = (fake: Fake, path: string, init: RequestInit & { ip?: string } = {}) => {
  const headers = new Headers(init.headers);
  headers.set("cf-connecting-ip", init.ip ?? "203.0.113.7");
  // deno-lint-ignore no-explicit-any
  return worker.fetch(new Request(`https://demo.test${path}`, { ...init, headers }), fake.env as any, ctx);
};
const askBody = (question: string): RequestInit => ({ method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ question }) });

function captureLogs(): { lines: string[]; restore(): void } {
  const original = console.log;
  const lines: string[] = [];
  console.log = (...a: unknown[]) => { lines.push(a.map(String).join(" ")); };
  return { lines, restore: () => { console.log = original; } };
}

test("GET / serves the UI with a CSP; GET /health reports the ingested chunk count", async () => {
  const fake = setup();
  const ui = await call(fake, "/");
  assert.equal(ui.status, 200);
  assert.match(ui.headers.get("content-security-policy") ?? "", /default-src 'none'/);
  assert.match(await ui.text(), /Kubernetes docs Q&amp;A/);
  const health = await (await call(fake, "/health")).json() as Record<string, any>;
  assert.equal(health.status, "ok");
  assert.equal(health.index.n_chunks, 2);
  assert.equal(health.llm_configured, true);
  assert.equal(health.limits.global_per_day, 300);
  assert.ok(!JSON.stringify(health).includes(API_KEY));
});

test("POST /ask answers end to end and writes one structured log line without secrets or question text", async () => {
  const fake = setup();
  const logs = captureLogs();
  let res: Response;
  try {
    res = await call(fake, "/ask", askBody("What is a Pod in Kubernetes?"));
  } finally {
    logs.restore();
  }
  assert.equal(res.status, 200);
  const out = await res.json() as Record<string, any>;
  assert.equal(out.decision, "answer");
  assert.equal(out.citations[0].chunk_id, CHUNKS[0].id);
  assert.equal(out.citations[0].url, CHUNKS[0].url);
  assert.equal(out.retrieval.mode, "hybrid_rerank");
  assert.equal(out.retrieval.hits.length, 2);
  assert.ok(out.retrieval.gate_score > 0.9, "raw logits from the reranker are mapped through a sigmoid");
  assert.equal(out.retrieval.hits[0].dense_score, 1);
  assert.equal(out.usage.prompt_tokens, 360);
  assert.equal(out.config.reranker_model, "@cf/baai/bge-reranker-base");
  assert.equal(logs.lines.length, 1);
  const line = JSON.parse(logs.lines[0]);
  assert.equal(line.decision, "answer");
  assert.equal(line.status, 200);
  assert.equal(line.path, "/ask");
  assert.ok(line.timings_ms.total >= 0 && line.cost_usd_est > 0 && line.ip_hash.length === 16);
  assert.ok(!logs.lines[0].includes(API_KEY) && !logs.lines[0].includes("What is a Pod") && !logs.lines[0].includes("203.0.113.7"));
});

test("out-of-domain question is refused without touching retrieval", async () => {
  const fake = setup();
  fake.ood = true;
  const out = await (await call(fake, "/ask", askBody("How do I bake banana bread?"))).json() as Record<string, any>;
  assert.equal(out.decision, "refuse");
  assert.equal(out.reason, "out_of_domain");
  assert.ok(!fake.sql.some((s) => s.includes("chunks_fts MATCH")));
});

test("LLM failure becomes refuse / llm_error (HTTP 200), the key never appears in the body", async () => {
  const fake = setup();
  fake.llmStatus = 401;
  const res = await call(fake, "/ask", askBody("What is a Pod?"));
  const text = await res.text();
  assert.equal(res.status, 200);
  assert.equal(JSON.parse(text).reason, "llm_error");
  assert.ok(!text.includes(API_KEY));
});

test("rate limit: third question from one address in an hour gets 429 + Retry-After; admin token is exempt", async () => {
  const fake = setup();
  assert.equal((await call(fake, "/ask", askBody("What is a Pod?"))).status, 200);
  assert.equal((await call(fake, "/ask", askBody("What is a Pod?"))).status, 200);
  const limited = await call(fake, "/ask", askBody("What is a Pod?"));
  assert.equal(limited.status, 429);
  assert.ok(Number(limited.headers.get("retry-after")) > 0);
  assert.equal((await call(fake, "/ask", { ...askBody("What is a Pod?"), ip: "198.51.100.9" })).status, 200);
  const admin = await call(fake, "/ask", { ...askBody("What is a Pod?"), headers: { authorization: "Bearer admin-secret" } });
  assert.equal(admin.status, 200);
});

test("rate limit: addresses inside one IPv6 /64 share a counter", async () => {
  const fake = setup();
  const from = (ip: string) => call(fake, "/ask", { ...askBody("What is a Pod?"), ip });
  assert.equal((await from("2001:db8:1:2::1")).status, 200);
  assert.equal((await from("2001:db8:1:2:aaaa::2")).status, 200);
  assert.equal((await from("2001:db8:1:2:bbbb:cccc:dddd:3")).status, 429);
});

test("global daily cap returns 429", async () => {
  const fake = setup({ RATE_GLOBAL_PER_DAY: "1", RATE_PER_IP_PER_HOUR: "50" });
  assert.equal((await call(fake, "/ask", askBody("What is a Pod?"))).status, 200);
  const capped = await call(fake, "/ask", { ...askBody("What is a Pod?"), ip: "198.51.100.9" });
  assert.equal(capped.status, 429);
  assert.match((await capped.json() as { detail: string }).detail, /daily question cap/);
});

test("input validation and configuration errors", async () => {
  const fake = setup();
  assert.equal((await call(fake, "/ask", { method: "POST", body: "not json" })).status, 400);
  assert.equal((await call(fake, "/ask", askBody("ab"))).status, 422);
  assert.equal((await call(fake, "/ask", askBody("x".repeat(5000)))).status, 413);
  assert.equal((await call(fake, "/ask")).status, 405);
  assert.equal((await call(fake, "/nope")).status, 404);
  const noLlm = setup({ LLM_API_KEY: "" });
  assert.equal((await call(noLlm, "/ask", askBody("What is a Pod?"))).status, 503);
});

test("admin endpoints need the bearer token; schema, ingest and embed work with it", async () => {
  const fake = setup();
  const auth = { authorization: "Bearer admin-secret" };
  assert.equal((await call(fake, "/admin/schema", { method: "POST" })).status, 401);
  assert.equal((await call(fake, "/admin/schema", { method: "POST", headers: { authorization: "Bearer wrong" } })).status, 401);
  assert.equal((await call(fake, "/admin/schema", { method: "GET", headers: auth })).status, 405);
  assert.deepEqual(await (await call(fake, "/admin/schema", { method: "POST", headers: auth })).json(), { ok: true, statements: 4 });
  const ingest = await (await call(fake, "/admin/ingest?part=0", { method: "POST", headers: auth })).json() as Record<string, any>;
  assert.equal(ingest.rows, 2);
  assert.equal(ingest.file, "chunks-000.jsonl");
  assert.equal((await call(fake, "/admin/ingest?part=7", { method: "POST", headers: auth })).status, 404);
  assert.equal((await call(fake, "/admin/ingest?part=abc", { method: "POST", headers: auth })).status, 422);
  const emb = await (await call(fake, "/admin/embed", { method: "POST", headers: auth, body: JSON.stringify({ text: "What is a Pod?" }) })).json() as Record<string, any>;
  assert.equal(emb.dim, 4);
  assert.equal(emb.norm, 1);
  assert.equal(emb.pooling, "cls");
  const disabled = setup({ ADMIN_TOKEN: "" });
  assert.equal((await call(disabled, "/admin/schema", { method: "POST", headers: auth })).status, 503);
});

test("a vector download that never finishes times out with 503; the next request starts a fresh load", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  // fresh module instance = fresh isolate state (no vectors cached by the earlier tests)
  const fresh = (await import("../src/index.ts?isolate=timeout")).default as typeof worker;
  const fake = setup({ RATE_PER_IP_PER_HOUR: "50" });
  const inner = globalThis.fetch;
  let stall = true;
  let binFetches = 0;
  globalThis.fetch = ((input: string | URL | Request, init?: RequestInit) => {
    if (String(input).endsWith("/emb-int8.bin")) {
      binFetches++;
      if (stall) return new Promise<Response>(() => {});
    }
    return inner(input, init);
  }) as typeof fetch;
  const send = () => {
    const req = new Request("https://demo.test/ask", { ...askBody("What is a Pod?"), headers: { "content-type": "application/json", "cf-connecting-ip": "203.0.113.7" } });
    // deno-lint-ignore no-explicit-any
    return fresh.fetch(req, fake.env as any, ctx);
  };
  const logs = captureLogs();
  try {
    let settled = false;
    const pending = send().finally(() => { settled = true; });
    // Wait until the load has really stalled: a fixed number of ticks can end before the
    // timeout timer exists on a slow machine, and the mocked clock would then never fire it.
    // `settled` ends the wait if the request fails before the download starts.
    while (binFetches === 0 && !settled) await new Promise((resolve) => setImmediate(resolve));
    t.mock.timers.tick(10_000);
    const res = await pending;
    assert.equal(res.status, 503);
    assert.match(logs.lines.join("\n"), /corpus vectors load timed out/);
    stall = false;
    const ok = await send();
    assert.equal(ok.status, 200);
    assert.equal((await ok.json() as { decision: string }).decision, "answer");
    assert.equal(binFetches, 2, "the stalled promise was dropped and a new download was started");
  } finally {
    logs.restore();
  }
});
