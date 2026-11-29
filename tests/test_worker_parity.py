"""The Cloudflare Worker must use the same prompts, prices and defaults as the Python pipeline."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_generator():
    spec = importlib.util.spec_from_file_location("gen_worker_constants", ROOT / "scripts" / "gen_worker_constants.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_worker_constants_are_generated_from_the_python_pipeline():
    gen = _load_generator()
    assert gen.OUT.read_text() == gen.render(), "run: python scripts/gen_worker_constants.py"


def test_worker_defaults_match_the_evaluated_settings(monkeypatch):
    from src import config

    gen = _load_generator()
    text = gen.render()
    fields = config.Settings.__dataclass_fields__
    assert fields["candidate_k"].default == 30 and '"candidate_k": 30' in text
    assert fields["rrf_k"].default == 60 and '"rrf_k": 60' in text
    assert fields["min_confidence"].default == 0.5 and '"min_confidence": 0.5' in text
    assert f'"generator_model": "{fields["generator_model"].default}"' in text
    assert f'"judge_model": "{fields["judge_model"].default}"' in text
