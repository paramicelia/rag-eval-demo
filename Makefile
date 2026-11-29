.PHONY: setup data ingest index test lint ask serve evalset retrieval-eval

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
	$(PY) -m ruff check src tests evals

# usage: make ask Q="What is a Pod?"
ask:
	$(PY) -m src.cli "$(Q)"

serve:
	$(PY) -m uvicorn src.api:app --host 0.0.0.0 --port 7860

# generate + filter the eval question set (needs LLM_API_KEY; LLM calls are cached on disk)
evalset:
	$(PY) -m evals.generate --n-candidates 340 --seed 13

# retrieval-only metrics, no LLM needed
retrieval-eval:
	$(PY) -m evals.retrieval_eval --split test
