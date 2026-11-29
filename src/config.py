"""Central configuration. Everything is overridable through environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: load .env when python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent

# Pinned corpus commit (kubernetes/website). Keep in sync with scripts/fetch_corpus.sh.
CORPUS_REPO = "https://github.com/kubernetes/website"
CORPUS_COMMIT = "38552b318453cbf9e282f36262a6f163bb7a8017"
DOCS_BASE_URL = "https://kubernetes.io/docs/"

# Auto-generated reference subtrees (API field dumps, CLI flag dumps). They are excluded
# from the index: they are huge, highly repetitive and add little for question answering.
EXCLUDED_SUBTREES = (
    "reference/kubernetes-api/",
    "reference/config-api/",
    "reference/command-line-tools-reference/",
    "reference/kubectl/generated/",
    "reference/setup-tools/kubeadm/generated/",
    "doc-contributor-tools/",
    "test.md",  # formatting smoke-test page of the docs site, not documentation
)

RETRIEVAL_MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")

# List prices used ONLY for the "estimated at list price" cost figure, USD per 1M tokens
# (input, output). The demo itself runs on a flat subscription, so real marginal cost is 0.
# TODO(run 3): re-verify against a named provider price page and cite it in the README.
LIST_PRICE_PER_1M = {
    "openai/gpt-oss-20b": (0.075, 0.30),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "meta-llama/llama-3.3-70b-instruct": (0.59, 0.79),
    "qwen/qwen3-32b": (0.29, 0.59),
}
DEFAULT_PRICE_PER_1M = (0.50, 1.00)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    raw_dir: Path = field(default_factory=lambda: Path(_env("RAW_DIR", str(ROOT / "data/raw/website"))))
    processed_dir: Path = field(default_factory=lambda: Path(_env("PROCESSED_DIR", str(ROOT / "data/processed"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", str(ROOT / "data/index"))))
    cache_dir: Path = field(default_factory=lambda: Path(_env("CACHE_DIR", str(ROOT / ".cache"))))

    # chunking (sizes in whitespace-separated words)
    chunk_max_words: int = int(_env("CHUNK_MAX_WORDS", "220"))
    chunk_min_words: int = int(_env("CHUNK_MIN_WORDS", "40"))
    chunk_overlap_words: int = int(_env("CHUNK_OVERLAP_WORDS", "40"))

    # retrieval
    embedding_model: str = _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model: str = _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    retrieval_mode: str = _env("RETRIEVAL_MODE", "hybrid_rerank")
    top_k: int = int(_env("TOP_K", "5"))
    candidate_k: int = int(_env("CANDIDATE_K", "30"))
    rrf_k: int = int(_env("RRF_K", "60"))

    # Retrieval gate thresholds per mode. RRF scores are rank-derived and cannot be
    # thresholded, so the gate uses the reranker probability (hybrid_rerank), the best
    # dense cosine (dense / hybrid) or the raw BM25 score (bm25). Tune on the dev split.
    gate_min_rerank: float = float(_env("GATE_MIN_RERANK", "0.05"))
    gate_min_dense: float = float(_env("GATE_MIN_DENSE", "0.55"))
    gate_min_bm25: float = float(_env("GATE_MIN_BM25", "4.0"))

    # LLM (OpenAI-compatible endpoint)
    llm_base_url: str = _env("LLM_BASE_URL", "https://nano-gpt.com/api/subscription/v1")
    llm_api_key: str = _env("LLM_API_KEY", "")
    generator_model: str = _env("GENERATOR_MODEL", "openai/gpt-oss-20b")
    judge_model: str = _env("JUDGE_MODEL", "meta-llama/llama-3.3-70b-instruct")
    llm_timeout_s: float = float(_env("LLM_TIMEOUT_S", "60"))
    llm_max_retries: int = int(_env("LLM_MAX_RETRIES", "5"))
    llm_cache: bool = _env("LLM_CACHE", "1") == "1"

    # confidence gate
    min_confidence: float = float(_env("MIN_CONFIDENCE", "0.5"))


settings = Settings()
