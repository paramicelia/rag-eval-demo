import assert from "node:assert/strict";
import { test } from "node:test";

import { GEN_SYSTEM, GROUNDING_SYSTEM, OOD_SYSTEM } from "../src/constants.ts";
import {
  clampConfidence, embedText, estimateCostUsd, extractCitations, formatContext, ftsQuery, fusedOrder, intEnv,
  l2normalize, LLMError, parseJson, rateKeys, rateLimitSubject, rerankText, rerankToProb, rrfFuse, scanTopK, sigmoid, validateQuestion,
} from "../src/logic.ts";

test("prompts are present and ask for JSON", () => {
  for (const p of [OOD_SYSTEM, GEN_SYSTEM, GROUNDING_SYSTEM]) assert.match(p, /Reply with a JSON object only/);
});

test("rrfFuse: score = sum of 1 / (k + rank), documents in both rankings win", () => {
  const fused = rrfFuse([["a", "b", "c"], ["b", "d"]], 60);
  assert.equal(fused.get("a"), 1 / 61);
  assert.equal(fused.get("b"), 1 / 62 + 1 / 61);
  assert.deepEqual(fusedOrder(fused), ["b", "a", "d", "c"]);
});

test("fusedOrder breaks ties by id", () => {
  assert.deepEqual(fusedOrder(rrfFuse([["z"], ["a"]])), ["a", "z"]);
});

test("parseJson strips think blocks and code fences and takes the outermost object", () => {
  assert.deepEqual(parseJson('{"a": 1}'), { a: 1 });
  assert.deepEqual(parseJson('<think>hmm {"x": 0}</think>```json\n{"a": 2}\n```'), { a: 2 });
  assert.deepEqual(parseJson('Sure! {"a": {"b": 3}} done'), { a: { b: 3 } });
  assert.throws(() => parseJson("no json here"), LLMError);
  assert.throws(() => parseJson("[1, 2]"), LLMError);
});

test("extractCitations merges [n] markers with the citations list and drops out-of-range numbers", () => {
  assert.deepEqual(extractCitations("Pods [2] are small [1][2].", [3, "4", "x", 9, 2.0], 4), [1, 2, 3, 4]);
  assert.deepEqual(extractCitations("no markers", undefined, 5), []);
  assert.deepEqual(extractCitations("[0] [6]", [], 5), []);
});

test("clampConfidence mirrors float() + clamp, bad values become 0", () => {
  assert.equal(clampConfidence(0.7), 0.7);
  assert.equal(clampConfidence("0.9"), 0.9);
  assert.equal(clampConfidence(5), 1);
  assert.equal(clampConfidence(-1), 0);
  assert.equal(clampConfidence("high"), 0);
  assert.equal(clampConfidence(null), 0);
  assert.equal(clampConfidence(undefined), 0);
});

test("formatContext numbers passages and truncates to max words", () => {
  const ctx = formatContext([{ title: "Pods", section: "Lifecycle", text: "a b  c d" }, { title: "Service", section: "", text: "x" }], 3);
  assert.equal(ctx, "[1] Pods > Lifecycle\na b c\n\n[2] Service\nx");
  assert.equal(embedText({ title: "Pods", section: "", text: "t" }), "Pods\nt");
});

test("scanTopK equals a naive float scan (incl. dims not divisible by 4)", () => {
  for (const dim of [384, 7]) {
    const n = 300;
    let seed = 42;
    const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
    const m = new Int8Array(n * dim).map(() => Math.round(rnd() * 254 - 127));
    const q = l2normalize(Array.from({ length: dim }, () => rnd() - 0.5));
    const naive = Array.from({ length: n }, (_, r) => {
      let s = 0;
      for (let j = 0; j < dim; j++) s += q[j] * m[r * dim + j];
      return { r, s };
    }).sort((a, b) => b.s - a.s || a.r - b.r).slice(0, 30);
    const top = scanTopK(m, n, dim, q, 30);
    assert.deepEqual(top.rows, naive.map((x) => x.r));
    top.scores.forEach((s, i) => assert.ok(Math.abs(s - naive[i].s) < 1e-3));
  }
});

test("scanTopK clamps k to the corpus size and prefers the lower row on ties", () => {
  const m = new Int8Array([1, 0, 1, 0, 0, 1]);
  const top = scanTopK(m, 3, 2, new Float32Array([1, 0]), 10);
  assert.deepEqual(top.rows, [0, 1, 2]);
});

test("ftsQuery quotes terms, drops stopwords and punctuation, returns null when nothing is left", () => {
  assert.equal(ftsQuery('What is a "kube-apiserver" flag?'), '"kube" OR "apiserver" OR "flag"');
  assert.equal(ftsQuery("what is the"), null);
  assert.equal(ftsQuery("pod pod POD"), '"pod"');
  assert.ok(!/[^a-z0-9" OR]/.test(ftsQuery("a) OR 1=1; DROP TABLE chunks --")!));
});

test("rerankToProb: auto detects logits, prob keeps values", () => {
  assert.deepEqual(rerankToProb([0.9, 0.1]), [0.9, 0.1]);
  assert.deepEqual(rerankToProb([2, -3]), [sigmoid(2), sigmoid(-3)]);
  assert.deepEqual(rerankToProb([0.5], "logit"), [sigmoid(0.5)]);
  assert.deepEqual(rerankToProb([2], "prob"), [2]);
});

test("rateKeys: hourly per-IP key, daily global key, retry-after until the window ends", () => {
  const now = Date.UTC(2026, 10, 29, 4, 30, 0);
  const k = rateKeys("abc", now);
  assert.equal(k.ip.key, "ip:abc:2026-11-29T04");
  assert.equal(k.ip.retryAfter, 1800);
  assert.equal(k.global.key, "global:2026-11-29");
  assert.equal(k.global.retryAfter, 19.5 * 3600);
  assert.equal(k.global.expiresAt, Date.UTC(2026, 10, 30) / 1000);
});

test("validateQuestion enforces 3-500 characters", () => {
  assert.deepEqual(validateQuestion({ question: "  What is a Pod?  " }), { ok: true, question: "What is a Pod?" });
  assert.equal(validateQuestion({ question: "ab" }).ok, false);
  assert.equal(validateQuestion({ question: "x".repeat(501) }).ok, false);
  assert.equal(validateQuestion({ question: 42 }).ok, false);
  assert.equal(validateQuestion(null).ok, false);
});

test("estimateCostUsd uses the list price table and a fallback", () => {
  assert.equal(estimateCostUsd("openai/gpt-oss-20b", 1_000_000, 1_000_000), 0.5);
  assert.equal(estimateCostUsd("unknown/model", 1_000_000, 0), 0.5);
  assert.equal(intEnv("0.3", 1), 0.3);
  assert.equal(intEnv(undefined, 7), 7);
  assert.equal(intEnv("abc", 7), 7);
});

test("rateLimitSubject: IPv4 unchanged, IPv6 collapses to /64, IPv4-mapped to IPv4", () => {
  assert.equal(rateLimitSubject("203.0.113.7"), "203.0.113.7");
  assert.equal(rateLimitSubject("2001:0DB8:1:2:aaaa:bbbb:cccc:dddd"), "2001:db8:1:2::/64");
  assert.equal(rateLimitSubject("2001:db8:1:2:1::1"), rateLimitSubject("2001:db8:1:2:ffff:eeee:dddd:cccc"));
  assert.notEqual(rateLimitSubject("2001:db8:1:2::1"), rateLimitSubject("2001:db8:1:3::1"));
  assert.equal(rateLimitSubject("2001:db8::1"), "2001:db8:0:0::/64");
  assert.equal(rateLimitSubject("::1"), "0:0:0:0::/64");
  assert.equal(rateLimitSubject("::FFFF:198.51.100.4"), "198.51.100.4");
});

test("rerankText: title > section, then the first maxWords words", () => {
  assert.equal(rerankText({ title: "Pods", section: "Using", text: "a  b\nc d e" }, 3), "Pods > Using\na b c");
  assert.equal(rerankText({ title: "Pods", text: "a b" }, 10), "Pods\na b");
});

test("clampConfidence maps booleans like Python float(bool)", () => {
  assert.equal(clampConfidence(true), 1);
  assert.equal(clampConfidence(false), 0);
});
