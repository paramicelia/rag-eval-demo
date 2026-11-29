# rag-eval-demo

Retrieval-augmented QA over the Kubernetes documentation (CC BY 4.0) with guardrail layers
(out-of-domain check, retrieval gate, cited generation, grounding judge, confidence gate) and an eval suite
of 329 questions (295 in-domain, 34 out-of-domain / unanswerable) with a fixed held-out test split.

**Status: work in progress.** Current eval numbers (held-out test split, real runs): [evals/RESULTS.md](evals/RESULTS.md).
Live demo, CI release gate and tracing are being added.

Corpus license and attribution: [DATA_LICENSE.md](DATA_LICENSE.md). Code: MIT. Author: Danilo Polishchuk.
