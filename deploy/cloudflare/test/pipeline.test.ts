import assert from "node:assert/strict";
import { test } from "node:test";

import { DEFAULTS, GEN_SYSTEM, GROUNDING_SYSTEM, OOD_SYSTEM } from "../src/constants.ts";
import { LLMError } from "../src/logic.ts";
import { ask } from "../src/pipeline.ts";
import type { Hit, PipelineConfig, PipelineDeps, RetrievalResult } from "../src/pipeline.ts";

const CFG: PipelineConfig = {
  retrieval_mode: "hybrid_rerank", generator_model: "openai/gpt-oss-20b", judge_model: "meta-llama/llama-3.3-70b-instruct",
  top_k: 5, min_confidence: 0.5, check_ood: true, check_grounding: true, max_passage_words: DEFAULTS.max_passage_words,
  ood_max_tokens: 600, generation_max_tokens: 1800, grounding_max_tokens: 700,
};

const hit = (n: number): Hit => ({
  chunk_id: `concepts/pods#00${n}`, doc_id: "concepts/pods", url: "https://kubernetes.io/docs/concepts/pods/",
  title: "Pods", section: `S${n}`, text: `passage ${n}`, score: 0.9, dense_score: 0.8, bm25_score: 7, rrf_score: 0.03,
  rerank_score: 0.9,
});

function fakeDeps(over: {
  ood?: unknown; gen?: unknown; grounding?: unknown; retrieval?: Partial<RetrievalResult>; fail?: string;
} = {}): PipelineDeps & { calls: string[] } {
  let clock = 0;
  const calls: string[] = [];
  return {
    calls,
    now: () => (clock += 10),
    async chatJson(model, system, _user, _maxTokens) {
      const layer = system === OOD_SYSTEM ? "ood" : system === GEN_SYSTEM ? "generation" : system === GROUNDING_SYSTEM ? "grounding" : "?";
      calls.push(`${layer}:${model}`);
      if (over.fail === layer) throw new LLMError("LLM request failed: HTTP 401");
      const data = layer === "ood" ? (over.ood ?? { in_domain: true })
        : layer === "generation" ? (over.gen ?? { answerable: true, answer: "Pods are small [1].", citations: [2], confidence: 0.9 })
        : (over.grounding ?? { verdict: "grounded", unsupported_claims: [] });
      return { data: data as Record<string, unknown>, res: { text: "{}", model, prompt_tokens: 100, completion_tokens: 10, latency_ms: 5 } };
    },
    async retrieve() {
      calls.push("retrieve");
      return { hits: [hit(1), hit(2)], mode: "hybrid_rerank", gate_score: 0.9, gate_threshold: 0.2, timings_ms: { embed: 1, rerank: 2 }, ...over.retrieval };
    },
  };
}

// key order of the Python pipeline's output (src/pipeline.py)
const PY_KEYS = ["question", "decision", "reason", "answer", "citations", "retrieval", "grounding", "confidence", "config",
  "timings_ms", "usage", "cost_estimate"];

test("answer path: same JSON shape as the Python pipeline, citations resolved, cost summed", async () => {
  const deps = fakeDeps();
  const out = await ask("What is a Pod?", CFG, deps);
  assert.deepEqual(Object.keys(out), PY_KEYS);
  assert.equal(out.decision, "answer");
  assert.equal(out.reason, null);
  assert.equal(out.answer, "Pods are small [1].");
  assert.deepEqual(out.citations.map((c: { n: number }) => c.n), [1, 2]);
  assert.deepEqual(Object.keys(out.citations[0]), ["n", "chunk_id", "url", "title", "section"]);
  assert.deepEqual(out.grounding, { verdict: "grounded", unsupported_claims: [] });
  assert.deepEqual(Object.keys(out.timings_ms), ["ood", "retrieval", "retrieval.embed", "retrieval.rerank", "generation", "grounding", "total"]);
  assert.deepEqual(Object.keys(out.usage.by_layer), ["ood", "generation", "grounding"]);
  assert.equal(out.usage.prompt_tokens, 300);
  assert.equal(out.retrieval.hits[0].text, undefined, "passage text is not echoed in the response");
  assert.equal(out.retrieval.gate_threshold, 0.2);
  assert.ok(out.cost_estimate.usd > 0);
  assert.match(out.cost_estimate.label, /list price/);
  assert.deepEqual(deps.calls, ["ood:openai/gpt-oss-20b", "retrieve", "generation:openai/gpt-oss-20b", "grounding:meta-llama/llama-3.3-70b-instruct"]);
});

test("out-of-domain question is refused before retrieval", async () => {
  const deps = fakeDeps({ ood: { in_domain: false, reason: "cooking" } });
  const out = await ask("How do I bake bread?", CFG, deps);
  assert.equal(out.decision, "refuse");
  assert.equal(out.reason, "out_of_domain");
  assert.equal(out.retrieval, null);
  assert.deepEqual(deps.calls, ["ood:openai/gpt-oss-20b"]);
});

test("retrieval gate: low score or no hits -> not_in_docs / low_retrieval, no generation call", async () => {
  for (const retrieval of [{ gate_score: 0.1 }, { hits: [] }]) {
    const deps = fakeDeps({ retrieval });
    const out = await ask("What is a Quantum Scheduler?", CFG, deps);
    assert.equal(out.decision, "not_in_docs");
    assert.equal(out.reason, "low_retrieval");
    assert.ok(!deps.calls.some((c) => c.startsWith("generation")));
  }
});

test("gate passes when the score equals the threshold", async () => {
  const out = await ask("q?", CFG, fakeDeps({ retrieval: { gate_score: 0.2 } }));
  assert.equal(out.decision, "answer");
});

test("model abstains -> not_in_docs / model_abstained", async () => {
  for (const gen of [{ answerable: false, answer: "" }, { answerable: true, answer: "  " }, { answerable: true, answer: 0 }, { answerable: true, answer: false }, { answerable: true, answer: [] }]) {
    const out = await ask("q?", CFG, fakeDeps({ gen }));
    assert.equal(out.decision, "not_in_docs");
    assert.equal(out.reason, "model_abstained");
    assert.equal(out.answer, null);
  }
});

test("ungrounded or partially grounded answer is withheld", async () => {
  for (const verdict of ["ungrounded", "partially_grounded", ""]) {
    const out = await ask("q?", CFG, fakeDeps({ grounding: { verdict, unsupported_claims: ["x"] } }));
    assert.equal(out.decision, "refuse");
    assert.equal(out.reason, "ungrounded");
    assert.equal(out.answer, null);
  }
});

test("confidence gate: no citations or confidence below the minimum -> refuse / low_confidence", async () => {
  const noCites = await ask("q?", CFG, fakeDeps({ gen: { answerable: true, answer: "Pods exist.", citations: [], confidence: 0.9 } }));
  assert.equal(noCites.reason, "low_confidence");
  const lowConf = await ask("q?", CFG, fakeDeps({ gen: { answerable: true, answer: "Pods [1].", confidence: 0.3 } }));
  assert.equal(lowConf.reason, "low_confidence");
  assert.equal(lowConf.answer, null);
});

test("LLM failure -> refuse / llm_error with the error message, never a thrown exception", async () => {
  const out = await ask("q?", CFG, fakeDeps({ fail: "generation" }));
  assert.equal(out.decision, "refuse");
  assert.equal(out.reason, "llm_error");
  assert.equal(out.error, "LLM request failed: HTTP 401");
  assert.ok("timings_ms" in out && "usage" in out);
});

test("non-LLM errors (retrieval) propagate so the handler can answer 503", async () => {
  const deps = fakeDeps();
  deps.retrieve = async () => { throw new Error("d1 down"); };
  await assert.rejects(() => ask("q?", CFG, deps), /d1 down/);
});

test("onSpan receives one span per executed layer", async () => {
  const spans: string[] = [];
  const deps = fakeDeps();
  deps.onSpan = (s) => { spans.push(s.name); assert.ok(s.end_ms >= s.start_ms); };
  await ask("q?", CFG, deps);
  assert.deepEqual(spans, ["ood", "retrieval", "generation", "grounding"]);
});
