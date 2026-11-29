"""FastAPI app: POST /ask, GET /health.  Run:  uvicorn src.api:app --port 7860"""

from __future__ import annotations

import json
import os
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .config import settings
from .ratelimit import RateLimiter

Mode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: Mode | None = None


def client_ip(request: Request) -> str:
    # Behind a trusted reverse proxy (e.g. a hosted Space) the client address is the first forwarded hop.
    if os.environ.get("TRUST_PROXY", "0") == "1":
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def create_app(pipeline: Any = None, limiter: RateLimiter | None = None) -> FastAPI:
    app = FastAPI(title="rag-eval-demo", version="0.1.0")
    state: dict[str, Any] = {"pipeline": pipeline}
    limiter = limiter or RateLimiter(
        per_ip_per_minute=int(os.environ.get("RATE_PER_IP_PER_MINUTE", "10")),
        per_ip_per_day=int(os.environ.get("RATE_PER_IP_PER_DAY", "100")),
        global_per_day=int(os.environ.get("RATE_GLOBAL_PER_DAY", "2000")),
    )

    def get_pipeline() -> Any:
        if state["pipeline"] is None:  # built lazily so importing the module stays cheap
            from .llm import LLMClient
            from .pipeline import Pipeline
            from .retriever import Retriever
            from .tracing import build_tracer

            retriever = Retriever()
            retriever.warmup()
            state["pipeline"] = Pipeline(retriever, LLMClient(), tracer=build_tracer())
        return state["pipeline"]

    @app.get("/health")
    def health() -> dict:
        manifest_path = settings.index_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        return {
            "status": "ok" if manifest else "index_missing",
            "index": {k: manifest.get(k) for k in ("n_docs", "n_chunks", "corpus_commit", "embedding_model")},
            "retrieval_mode": settings.retrieval_mode,
            "generator_model": settings.generator_model,
            "judge_model": settings.judge_model,
            "llm_configured": bool(settings.llm_api_key),
        }

    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> dict:
        allowed, reason, retry_after = limiter.check(client_ip(request))
        if not allowed:
            raise HTTPException(status_code=429, detail=reason, headers={"Retry-After": str(retry_after)})
        return get_pipeline().ask(body.question.strip(), retrieval_mode=body.mode)

    return app


app = create_app()
