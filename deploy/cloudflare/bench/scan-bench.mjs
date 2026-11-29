// Benchmark of the Worker's dense retrieval step: brute-force dot products of one query against
// every int8 corpus vector + top-30 selection (src/logic.ts scanTopK).
//
//   node bench/scan-bench.mjs            (from deploy/cloudflare; uses ../data/emb-int8.bin when present)
//
// Node and workerd both run V8, but this is laptop/CI hardware, not Cloudflare's: treat the number as
// an order of magnitude for the 10 ms CPU budget of the Workers free plan, not as a measurement of it.
import { existsSync, readFileSync } from "node:fs";
import os from "node:os";
import { fileURLToPath } from "node:url";

import { l2normalize, scanTopK } from "../src/logic.ts";

const binPath = fileURLToPath(new URL("../../data/emb-int8.bin", import.meta.url));
const idsPath = fileURLToPath(new URL("../../data/ids.json", import.meta.url));
let n = 6807, dim = 384, m, source = "random int8 data";
if (existsSync(binPath) && existsSync(idsPath)) {
  const meta = JSON.parse(readFileSync(idsPath, "utf8"));
  const buf = readFileSync(binPath);
  n = meta.n; dim = meta.dim;
  m = new Int8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  source = "deploy/data/emb-int8.bin";
} else {
  m = new Int8Array(n * dim).map(() => Math.round(Math.random() * 254 - 127));
}

const queries = Array.from({ length: 300 }, () => l2normalize(Array.from({ length: dim }, () => Math.random() - 0.5)));
for (let i = 0; i < 50; i++) scanTopK(m, n, dim, queries[i], 30); // JIT warm-up
const times = [];
let cold = null;
for (const q of queries) {
  const t0 = performance.now();
  scanTopK(m, n, dim, q, 30);
  times.push(performance.now() - t0);
}
// "cold" = first call in a fresh function context is not reproducible here; report the first warm-up-free call instead
{
  const fresh = new Int8Array(m);
  const t0 = performance.now();
  scanTopK(fresh, n, dim, queries[0], 30);
  cold = performance.now() - t0;
}
times.sort((a, b) => a - b);
const pct = (p) => times[Math.min(times.length - 1, Math.floor(p * times.length))];
const t0 = performance.now();
JSON.parse(existsSync(idsPath) ? readFileSync(idsPath, "utf8") : "{}");
const parseMs = performance.now() - t0;

console.log(JSON.stringify({
  source, rows: n, dim, queries: times.length, top_k: 30,
  scan_ms_p50: +pct(0.5).toFixed(2), scan_ms_p95: +pct(0.95).toFixed(2), scan_ms_max: +times[times.length - 1].toFixed(2),
  scan_ms_on_fresh_buffer: +cold.toFixed(2), ids_json_parse_ms_once_per_isolate: +parseMs.toFixed(2),
  node: process.version, cpu: os.cpus()[0]?.model ?? "unknown",
}, null, 2));
