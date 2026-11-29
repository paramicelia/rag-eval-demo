// Port of src/pipeline.py: the same layers, prompts, decisions and JSON shape.
//
//   1. out-of-domain check    -> refuse      (reason: out_of_domain)
//   2. retrieval + score gate -> not_in_docs (reason: low_retrieval)
//   3. generation w/ citations -> not_in_docs (reason: model_abstained)
//   4. grounding check (judge) -> refuse      (reason: ungrounded)
//   5. confidence gate        -> refuse      (reason: low_confidence)
//                              -> answer
//
// The retriever and the LLM client are injected, so tests run with fakes (no network).

import { COST_LABEL, GEN_SYSTEM, GROUNDING_SYSTEM, OOD_SYSTEM } from "./constants.ts";
import { clampConfidence, estimateCostUsd, extractCitations, formatContext, LLMError, roundTo } from "./logic.ts";

export interface Hit {
  chunk_id: string;
  doc_id: string;
  url: string;
  title: string;
  section: string;
  text: string;
  score: number;
  dense_score: number | null;
  bm25_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
}

export interface RetrievalResult {
  hits: Hit[];
  mode: string;
  gate_score: number;
  gate_threshold: number;
  timings_ms: Record<string, number>;
}

export interface LLMResult {
  text: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  latency_ms: number;
}

export interface PipelineConfig {
  retrieval_mode: string;
  generator_model: string;
  judge_model: string;
  top_k: number;
  min_confidence: number;
  check_ood: boolean;
  check_grounding: boolean;
  max_passage_words: number;
  ood_max_tokens: number;
  generation_max_tokens: number;
  grounding_max_tokens: number;
}

export interface SpanRecord {
  name: string;
  start_ms: number;
  end_ms: number;
}

export interface PipelineDeps {
  chatJson(model: string, system: string, user: string, maxTokens: number): Promise<{ data: Record<string, unknown>; res: LLMResult }>;
  retrieve(question: string, k: number): Promise<RetrievalResult>;
  now(): number; // milliseconds
  onSpan?(span: SpanRecord): void;
}

// deno-lint-ignore no-explicit-any
export type AskResult = Record<string, any>;

export async function ask(question: string, cfg: PipelineConfig, deps: PipelineDeps): Promise<AskResult> {
  const tStart = deps.now();
  const timings: Record<string, number> = {};
  const usage: Record<string, AskResult> = {};
  const out: AskResult = {
    question,
    decision: null,
    reason: null,
    answer: null,
    citations: [],
    retrieval: null,
    grounding: null,
    confidence: null,
    config: {
      retrieval_mode: cfg.retrieval_mode,
      generator_model: cfg.generator_model,
      judge_model: cfg.judge_model,
      top_k: cfg.top_k,
    },
  };

  const record = (layer: string, res: LLMResult): void => {
    usage[layer] = {
      model: res.model,
      prompt_tokens: res.prompt_tokens,
      completion_tokens: res.completion_tokens,
      cost_usd: roundTo(estimateCostUsd(res.model, res.prompt_tokens, res.completion_tokens), 8),
      cached: false, // the Worker has no LLM cache; the key is kept for parity with the Python output
      latency_ms: res.latency_ms,
    };
  };

  const finish = (decision: string, reason: string | null): AskResult => {
    out.decision = decision;
    out.reason = reason;
    timings.total = roundTo(deps.now() - tStart, 1);
    out.timings_ms = timings;
    const layers = Object.values(usage);
    out.usage = {
      by_layer: usage,
      prompt_tokens: layers.reduce((s, u) => s + u.prompt_tokens, 0),
      completion_tokens: layers.reduce((s, u) => s + u.completion_tokens, 0),
    };
    out.cost_estimate = { usd: roundTo(layers.reduce((s, u) => s + u.cost_usd, 0), 8), label: COST_LABEL };
    return out;
  };

  const layer = async <T>(name: string, fn: () => Promise<T>): Promise<T> => {
    const t0 = deps.now();
    try {
      return await fn();
    } finally {
      const t1 = deps.now();
      timings[name] = roundTo(t1 - t0, 1);
      deps.onSpan?.({ name, start_ms: t0, end_ms: t1 });
    }
  };

  try {
    // 1. out-of-domain -----------------------------------------------------------
    if (cfg.check_ood) {
      const { data: verdict, res } = await layer("ood", () =>
        deps.chatJson(cfg.generator_model, OOD_SYSTEM, `Question: ${question}`, cfg.ood_max_tokens));
      record("ood", res);
      if (verdict.in_domain === false) return finish("refuse", "out_of_domain");
    }

    // 2. retrieval + gate --------------------------------------------------------
    const rr = await layer("retrieval", () => deps.retrieve(question, cfg.top_k));
    for (const [name, ms] of Object.entries(rr.timings_ms)) timings[`retrieval.${name}`] = ms;
    const hits = rr.hits;
    out.retrieval = {
      mode: rr.mode,
      gate_score: roundTo(rr.gate_score, 4),
      gate_threshold: rr.gate_threshold,
      hits: hits.map(({ text: _text, ...rest }) => rest),
    };
    if (!(hits.length > 0 && rr.gate_score >= rr.gate_threshold)) return finish("not_in_docs", "low_retrieval");

    // 3. generation with citations -----------------------------------------------
    const context = formatContext(hits, cfg.max_passage_words);
    const { data: gen, res: genRes } = await layer("generation", () =>
      deps.chatJson(cfg.generator_model, GEN_SYSTEM, `Context passages:\n${context}\n\nQuestion: ${question}`,
        cfg.generation_max_tokens));
    record("generation", genRes);
    const answer = String(gen.answer || "").trim();
    if (gen.answerable === false || !answer) return finish("not_in_docs", "model_abstained");

    const citedIdx = extractCitations(answer, gen.citations, hits.length);
    out.answer = answer;
    out.citations = citedIdx.map((n) => {
      const h = hits[n - 1];
      return { n, chunk_id: h.chunk_id, url: h.url, title: h.title, section: h.section };
    });
    const confidence = clampConfidence(gen.confidence);
    out.confidence = confidence;

    // 4. grounding check (judge model != generator model) ------------------------
    if (cfg.check_grounding) {
      const { data: g, res: gRes } = await layer("grounding", () =>
        deps.chatJson(cfg.judge_model, GROUNDING_SYSTEM, `Context passages:\n${context}\n\nAnswer to check:\n${answer}`,
          cfg.grounding_max_tokens));
      record("grounding", gRes);
      const verdict = String(g.verdict || "").toLowerCase();
      out.grounding = { verdict, unsupported_claims: Array.isArray(g.unsupported_claims) ? g.unsupported_claims : [] };
      if (verdict !== "grounded") {
        out.answer = null;
        return finish("refuse", "ungrounded");
      }
    }

    // 5. confidence gate ---------------------------------------------------------
    if (citedIdx.length === 0 || confidence < cfg.min_confidence) {
      out.answer = null;
      return finish("refuse", "low_confidence");
    }
    return finish("answer", null);
  } catch (e) {
    if (!(e instanceof LLMError)) throw e;
    out.answer = null;
    out.error = e.message;
    return finish("refuse", "llm_error");
  }
}
