.PHONY: setup data ingest index test lint ask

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
	$(PY) -m ruff check src tests scripts

# usage: make ask Q="What is a Pod?"
ask:
	$(PY) -m src.cli "$(Q)"
