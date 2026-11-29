"""Ask one question from the command line:  python -m src.cli "What is a Pod?" [--mode hybrid_rerank]"""

from __future__ import annotations

import argparse
import json

from .config import RETRIEVAL_MODES, settings
from .llm import LLMClient
from .pipeline import Pipeline, PipelineConfig
from .retriever import Retriever
from .tracing import build_tracer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", default=settings.retrieval_mode, choices=RETRIEVAL_MODES)
    ap.add_argument("--generator", default=settings.generator_model)
    ap.add_argument("--judge", default=settings.judge_model)
    args = ap.parse_args()
    cfg = PipelineConfig(retrieval_mode=args.mode, generator_model=args.generator, judge_model=args.judge)
    tracer = build_tracer()
    result = Pipeline(Retriever(), LLMClient(), cfg, tracer=tracer).ask(args.question)
    if tracer is not None:
        tracer.flush()  # short-lived process: export before exit
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
