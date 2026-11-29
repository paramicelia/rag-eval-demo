# Data license and attribution

The retrieval corpus is the English Kubernetes documentation.

| | |
|---|---|
| Source | https://github.com/kubernetes/website (`content/en/docs`) |
| Pinned commit | `38552b318453cbf9e282f36262a6f163bb7a8017` |
| License | [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) |
| Attribution | © The Kubernetes Authors. Published at https://kubernetes.io/docs/ |

## How the data is used

- The raw markdown is **not** stored in this repository. `make data` (see `scripts/fetch_corpus.sh`)
  fetches it reproducibly at the pinned commit.
- Derived files that contain documentation text **are** stored here, under the same CC BY 4.0 license:
  `deploy/data/chunks-*.jsonl` (the cleaned chunks the live Worker ingests), `evals/fixtures/smoke/chunks.jsonl`
  (a 50-page CI fixture) and the evidence quotes in `evals/data/`. `deploy/data/emb-int8.bin` holds
  embeddings of those chunks, not text.
- Changes made to the material: Hugo shortcodes, front matter, HTML comments and link targets are
  stripped; pages are split into heading-aware chunks (see `src/ingest.py`). Text is otherwise unmodified.
- Excluded subtrees (auto-generated API / CLI reference dumps): `reference/kubernetes-api/`,
  `reference/config-api/`, `reference/command-line-tools-reference/`, `reference/kubectl/generated/`,
  `reference/setup-tools/kubeadm/generated/`, plus the docs-site tooling pages `doc-contributor-tools/` and `test.md`.
- Answers produced by the demo quote or paraphrase this documentation and link back to the
  corresponding page on kubernetes.io.

This project is not affiliated with or endorsed by the Kubernetes project or the CNCF.
Kubernetes is a registered trademark of The Linux Foundation.

The **code** in this repository is licensed separately under the MIT License (see `LICENSE`).
