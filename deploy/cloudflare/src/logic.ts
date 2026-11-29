// Pure logic of the Worker (no I/O, no Cloudflare APIs), unit-tested with node:test.
// It mirrors src/retriever.py, src/llm.py and src/pipeline.py; prompts and prices live in the
// generated constants.ts.

import { DEFAULT_PRICE_PER_1M, LIST_PRICE_PER_1M } from "./constants.ts";

export class LLMError extends Error {}

export interface Chunk {
  id: string;
  doc_path: string;
  title: string;
  section: string;
  url: string;
  text: string;
}

export function roundTo(x: number, digits: number): number {
  const f = 10 ** digits;
  return Math.round(x * f) / f;
}

/** Estimated at list price (see constants.ts); the demo runs on a flat subscription. */
export function estimateCostUsd(model: string, promptTokens: number, completionTokens: number): number {
  const [pIn, pOut] = LIST_PRICE_PER_1M[model] ?? DEFAULT_PRICE_PER_1M;
  return (promptTokens * pIn + completionTokens * pOut) / 1_000_000;
}

/** Tolerant JSON extraction: strips <think> blocks and code fences, takes the outermost object. */
export function parseJson(text: string): Record<string, unknown> {
  const cleaned = (text ?? "")
    .replace(/<think>[\s\S]*?<\/think>/gi, "")
    .replace(/^```(?:json)?\s*|\s*```$/gm, "")
    .trim();
  const tryParse = (s: string): Record<string, unknown> | null => {
    try {
      const obj = JSON.parse(s);
      return obj !== null && typeof obj === "object" && !Array.isArray(obj) ? obj : null;
    } catch {
      return null;
    }
  };
  const whole = tryParse(cleaned);
  if (whole) return whole;
  const start = cleaned.indexOf("{");
  const end = cleaned.lastIndexOf("}");
  if (start !== -1 && end > start) {
    const inner = tryParse(cleaned.slice(start, end + 1));
    if (inner) return inner;
  }
  throw new LLMError("model did not return a JSON object");
}

/** Text that is embedded / reranked for a chunk: title and section give it context. */
export function embedText(c: { title: string; section?: string; text: string }): string {
  return `${c.title}${c.section ? " > " + c.section : ""}\n${c.text}`;
}

export function rerankText(c: { title: string; section?: string; text: string }, maxWords: number): string {
  const words = c.text.split(/\s+/).filter(Boolean).slice(0, maxWords).join(" ");
  return `${c.title}${c.section ? " > " + c.section : ""}\n${words}`;
}

export function rateLimitSubject(ip: string): string {
  if (!ip.includes(":")) return ip;
  const mapped = /^::ffff:(\d{1,3}(?:\.\d{1,3}){3})$/i.exec(ip);
  if (mapped) return mapped[1];
  const [headStr, tailStr] = ip.toLowerCase().split("::", 2);
  const head = headStr ? headStr.split(":") : [];
  const tail = tailStr ? tailStr.split(":") : [];
  const groups = ip.includes("::") ? [...head, ...Array(Math.max(0, 8 - head.length - tail.length)).fill("0"), ...tail] : head;
  const first = Array.from({ length: 4 }, (_, i) => (groups[i] ?? "0").replace(/^0+(?=.)/, "") || "0");
  return `${first.join(":")}::/64`;
}

export function formatContext(
  hits: { title: string; section?: string; text: string }[],
  maxWords = 260,
): string {
  return hits
    .map((h, i) => {
      const head = h.title + (h.section ? ` > ${h.section}` : "");
      const body = h.text.split(/\s+/).filter(Boolean).slice(0, maxWords).join(" ");
      return `[${i + 1}] ${head}\n${body}`;
    })
    .join("\n\n");
}

/** Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank). */
export function rrfFuse(rankings: string[][], k = 60): Map<string, number> {
  const scores = new Map<string, number>();
  for (const ranking of rankings) {
    ranking.forEach((id, i) => scores.set(id, (scores.get(id) ?? 0) + 1 / (k + i + 1)));
  }
  return scores;
}

/** Ids by descending fused score; ties are broken by chunk id (the Python side uses the row index). */
export function fusedOrder(fused: Map<string, number>): string[] {
  return [...fused.keys()].sort((a, b) => fused.get(b)! - fused.get(a)! || (a < b ? -1 : a > b ? 1 : 0));
}

export function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-Math.max(-50, Math.min(50, x))));
}

/**
 * Map reranker scores to relevance in [0, 1]. "auto": if any score is outside [0, 1] the model
 * returned raw logits and all scores get a sigmoid; otherwise they are taken as probabilities.
 */
export function rerankToProb(scores: number[], kind: "auto" | "prob" | "logit" = "auto"): number[] {
  const isLogit = kind === "logit" || (kind === "auto" && scores.some((s) => s < 0 || s > 1));
  return isLogit ? scores.map(sigmoid) : scores.slice();
}

/** Citation numbers used by the answer: [n] markers in the text plus the model's citations list. */
export function extractCitations(answer: string, listed: unknown, nHits: number): number[] {
  const cited: number[] = [];
  for (const m of answer.matchAll(/\[(\d+)\]/g)) cited.push(parseInt(m[1], 10));
  if (Array.isArray(listed)) {
    for (const n of listed) {
      if (typeof n === "number" && Number.isFinite(n)) cited.push(Math.trunc(n));
      else if (typeof n === "boolean") cited.push(n ? 1 : 0); // Python: bool is an int
      else if (typeof n === "string" && /^\d+$/.test(n)) cited.push(parseInt(n, 10));
    }
  }
  return [...new Set(cited.filter((n) => n >= 1 && n <= nHits))].sort((a, b) => a - b);
}

export function clampConfidence(v: unknown): number {
  if (v === undefined) return 0;
  if (typeof v === "boolean") return v ? 1 : 0;
  const x = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : NaN;
  return Number.isFinite(x) ? Math.max(0, Math.min(1, x)) : 0;
}

export function l2normalize(v: ArrayLike<number>): Float32Array {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const norm = Math.max(Math.sqrt(s), 1e-9);
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / norm;
  return out;
}

/**
 * Brute-force scan: dot product of the query with every int8 row, top k by score.
 * Returned scores are raw (divide by the export scale to get ~cosine). Ties: lower row first.
 */
export function scanTopK(
  m: Int8Array, n: number, dim: number, q: Float32Array, k: number,
): { rows: number[]; scores: number[] } {
  k = Math.min(k, n);
  const topRows = new Int32Array(k).fill(-1);
  const topScores = new Float64Array(k).fill(-Infinity);
  const dim4 = dim - (dim % 4);
  let floor = -Infinity; // score of the current k-th best
  for (let r = 0, off = 0; r < n; r++, off += dim) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    let j = 0;
    for (; j < dim4; j += 4) {
      s0 += q[j] * m[off + j];
      s1 += q[j + 1] * m[off + j + 1];
      s2 += q[j + 2] * m[off + j + 2];
      s3 += q[j + 3] * m[off + j + 3];
    }
    for (; j < dim; j++) s0 += q[j] * m[off + j];
    const s = s0 + s1 + s2 + s3;
    if (s > floor) {
      let p = k - 1; // insertion into the sorted top list
      while (p > 0 && topScores[p - 1] < s) {
        topScores[p] = topScores[p - 1];
        topRows[p] = topRows[p - 1];
        p--;
      }
      topScores[p] = s;
      topRows[p] = r;
      floor = topScores[k - 1];
    }
  }
  const rows: number[] = [];
  const scores: number[] = [];
  for (let i = 0; i < k; i++) {
    if (topRows[i] >= 0) {
      rows.push(topRows[i]);
      scores.push(topScores[i]);
    }
  }
  return { rows, scores };
}

const STOPWORDS = new Set(
  ("a an and are as at be but by can do does for from how i if in into is it its my no not of on or " +
    "should so such that the their then there these they this to was what when where which who why " +
    "will with would you your").split(" "),
);

/** FTS5 MATCH expression for a free-text question: quoted terms joined by OR (null if no usable term). */
export function ftsQuery(question: string, maxTerms = 24): string | null {
  const terms: string[] = [];
  for (const tok of question.toLowerCase().match(/[a-z0-9]+/g) ?? []) {
    if (tok.length < 2 || STOPWORDS.has(tok) || terms.includes(tok)) continue;
    terms.push(tok);
    if (terms.length >= maxTerms) break;
  }
  return terms.length ? terms.map((t) => `"${t}"`).join(" OR ") : null;
}

// ---- rate limiting (counters live in D1; these helpers only build keys and decide) -------------

export function hourBucket(nowMs: number): string {
  return new Date(nowMs).toISOString().slice(0, 13); // 2026-11-29T04
}

export function dayBucket(nowMs: number): string {
  return new Date(nowMs).toISOString().slice(0, 10); // 2026-11-29 (UTC day)
}

export function rateKeys(ipHash: string, nowMs: number) {
  const hourEnd = (Math.floor(nowMs / 3_600_000) + 1) * 3_600_000;
  const dayEnd = (Math.floor(nowMs / 86_400_000) + 1) * 86_400_000;
  return {
    ip: { key: `ip:${ipHash}:${hourBucket(nowMs)}`, expiresAt: Math.floor(hourEnd / 1000), retryAfter: Math.ceil((hourEnd - nowMs) / 1000) },
    global: { key: `global:${dayBucket(nowMs)}`, expiresAt: Math.floor(dayEnd / 1000), retryAfter: Math.ceil((dayEnd - nowMs) / 1000) },
  };
}

export function intEnv(v: string | undefined, dflt: number): number {
  const n = v === undefined || v === "" ? NaN : Number(v);
  return Number.isFinite(n) ? n : dflt;
}

export function validateQuestion(body: unknown): { ok: true; question: string } | { ok: false; detail: string } {
  const q = (body as { question?: unknown } | null)?.question;
  if (typeof q !== "string") return { ok: false, detail: "question must be a string" };
  const question = q.trim();
  if (question.length < 3 || q.length > 500) return { ok: false, detail: "question must be 3-500 characters" };
  return { ok: true, question };
}
