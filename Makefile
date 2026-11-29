.PHONY: smoke-gate setup data ingest index test lint ask serve evalset retrieval-eval tune-gates eval report

PY := .venv/bin/python

setup:
	uv venv --python 3.13 .venv
	uv pip install --python $(PY) -r requirements-dev.txt

data:
	bash scripts/fetch_corpus.sh

ingest: data
	$(PY) -m src.ingest

index: ingest
	$(PY) -m src.index

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests evals scripts

# CI release gate: retrieval-only smoke eval on the committed fixture, no LLM and no secrets
smoke-gate:
	IDX=$$(mktemp -d) && PROCESSED_DIR=evals/fixtures/smoke INDEX_DIR=$$IDX $(PY) -m src.index && \
	INDEX_DIR=$$IDX $(PY) -m evals.retrieval_eval --split all --questions evals/fixtures/smoke/questions.jsonl \
	  --modes bm25 dense hybrid --no-save --min-recall-at-5 0.90

# usage: make ask Q="What is a Pod?"
ask:
	$(PY) -m src.cli "$(Q)"

serve:
	$(PY) -m uvicorn src.api:app --host 0.0.0.0 --port 7860

# generate + filter the eval question set (needs LLM_API_KEY; LLM calls are cached on disk)
evalset:
	$(PY) -m evals.generate --n-candidates 520 --seed 13 --test-fraction 0.33

# retrieval-only metrics, no LLM needed
retrieval-eval:
	$(PY) -m evals.retrieval_eval --split test

# retrieval gate thresholds from the dev split only, no LLM needed
tune-gates:
	$(PY) -m evals.tune_gates

# full end-to-end eval of one config on the held-out split (needs LLM_API_KEY; cached)
# usage: make eval CONFIG=hybrid_rerank__gpt-oss-20b
eval:
	$(PY) -m evals.run_eval --config $(CONFIG) --split test

# rebuild evals/RESULTS.md from evals/results/*.json
report:
	$(PY) -m evals.report
