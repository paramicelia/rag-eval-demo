from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "export_for_worker.py"
spec = importlib.util.spec_from_file_location("export_for_worker", SCRIPT)
export_for_worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_for_worker)


def _chunks(n: int) -> list[dict]:
    return [
        {"chunk_id": f"concepts/pods#{i:03d}", "doc_id": "concepts/pods", "title": "Pods", "section": "Intro",
         "url": "https://kubernetes.io/docs/concepts/pods/", "text": f"text {i}", "n_words": 2}
        for i in range(n)
    ]


def test_export_writes_parts_and_manifest(tmp_path):
    manifest = export_for_worker.export(_chunks(250), tmp_path, part_size=100, corpus_commit="abc")
    assert manifest["n_chunks"] == 250 and manifest["n_parts"] == 3 and manifest["corpus_commit"] == "abc"
    files = sorted(p.name for p in tmp_path.glob("chunks-*.jsonl"))
    assert files == ["chunks-000.jsonl", "chunks-001.jsonl", "chunks-002.jsonl"]
    rows = [json.loads(line) for line in (tmp_path / "chunks-002.jsonl").read_text().splitlines()]
    assert len(rows) == 50
    assert rows[0] == {"id": "concepts/pods#200", "doc_path": "concepts/pods", "title": "Pods", "section": "Intro",
                       "url": "https://kubernetes.io/docs/concepts/pods/", "text": "text 200"}


def test_reexport_removes_stale_parts(tmp_path):
    export_for_worker.export(_chunks(250), tmp_path, part_size=100)
    manifest = export_for_worker.export(_chunks(120), tmp_path, part_size=100)
    assert manifest["n_parts"] == 2
    assert sorted(p.name for p in tmp_path.glob("chunks-*.jsonl")) == ["chunks-000.jsonl", "chunks-001.jsonl"]
