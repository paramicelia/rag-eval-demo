"""Ingest: Kubernetes docs markdown -> cleaned, heading-aware chunks with metadata.

Usage:  python -m src.ingest            (writes data/processed/chunks.jsonl + manifest.json)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from .config import CORPUS_COMMIT, CORPUS_REPO, DOCS_BASE_URL, EXCLUDED_SUBTREES, settings

HEADING_NAMES = {
    "prerequisites": "Before you begin",
    "whatsnext": "What's next",
    "objectives": "Objectives",
    "cleanup": "Cleaning up",
    "synopsis": "Synopsis",
    "seealso": "See also",
    "options": "Options",
}

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_DROP_BLOCKS = re.compile(r"\{\{[<%]\s*(mermaid|comment)\b.*?[>%]\}\}.*?\{\{[<%]\s*/\s*\1\s*[>%]\}\}", re.S)
_SHORTCODE = re.compile(r"\{\{[<%]\s*(/?)\s*([A-Za-z_][\w-]*)\s*(.*?)\s*[>%]\}\}", re.S)
_ATTR = re.compile(r'([\w-]+)\s*=\s*"([^"]*)"')
_FIRST_QUOTED = re.compile(r'"([^"]*)"')
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\((?:[^()]|\([^()]*\))*\)")
_REF_LINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_HTML_TAG = re.compile(
    r"</?(?:a|br|div|span|p|img|ul|ol|li|b|i|em|strong|sup|sub|details|summary|table|thead|tbody|tr|td|th|"
    r"figure|figcaption|kbd|small|u|center|hr|h[1-6])\b[^>]*>",
    re.I,
)
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_ANCHOR = re.compile(r"\s*\{#[^}]*\}\s*$")
_BLANKS = re.compile(r"\n{3,}")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    url: str
    title: str
    section: str
    text: str
    n_words: int


def _shortcode_sub(m: re.Match) -> str:
    closing, name, args = m.group(1), m.group(2).lower(), m.group(3)
    attrs = dict(_ATTR.findall(args))
    if closing:
        return "\n" if name in {"note", "warning", "caution", "alert", "tab", "tabs", "table"} else ""
    if name == "glossary_tooltip":
        return attrs.get("text") or attrs.get("term_id", "").replace("-", " ")
    if name == "heading":
        q = _FIRST_QUOTED.search(args)
        key = q.group(1) if q else ""
        return HEADING_NAMES.get(key, key.capitalize())
    if name in {"note", "warning", "caution"}:
        return f"\n{name.capitalize()}: "
    if name == "alert":
        return f"\n{attrs.get('title', 'Note')}: "
    if name == "feature-state":
        if "for_k8s_version" in attrs:
            return f"FEATURE STATE: Kubernetes {attrs['for_k8s_version']} [{attrs.get('state', '')}]"
        if "feature_gate_name" in attrs:
            return f"FEATURE STATE: feature gate {attrs['feature_gate_name']}"
        return ""
    if name in {"ref", "relref"}:
        q = _FIRST_QUOTED.search(args)
        return q.group(1) if q else ""
    if name == "code_sample":
        return f"[code sample: {attrs.get('file', '')}]"
    if name == "tab":
        return f"\n{attrs.get('name', '')}:\n" if attrs.get("name") else "\n"
    if name == "skew":
        return "1.XX"
    if name == "param":
        return "v1.XX" if "version" in args.lower() else ""
    return ""


def clean_markdown(body: str) -> str:
    """Strip Hugo shortcodes / HTML noise while keeping the readable text."""
    body = _HTML_COMMENT.sub("", body)
    body = _DROP_BLOCKS.sub("", body)
    body = _SHORTCODE.sub(_shortcode_sub, body)
    body = _IMAGE.sub("", body)
    body = _LINK.sub(r"\1", body)
    body = _REF_LINK.sub(r"\1", body)
    body = _HTML_TAG.sub("", body)
    body = "\n".join(line.rstrip() for line in body.splitlines())
    return _BLANKS.sub("\n\n", body).strip()


def parse_front_matter(raw: str) -> tuple[dict, str]:
    m = _FRONT_MATTER.match(raw)
    if not m:
        return {}, raw
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, raw[m.end():]


def doc_id_for(rel_path: str) -> str:
    """'concepts/workloads/pods/_index.md' -> 'concepts/workloads/pods'."""
    p = rel_path[:-3] if rel_path.endswith(".md") else rel_path
    if p.endswith("/_index") or p.endswith("/index"):
        p = p.rsplit("/", 1)[0]
    elif p in {"_index", "index"}:
        p = ""
    return p.lower()


def url_for(doc_id: str) -> str:
    return DOCS_BASE_URL + (doc_id + "/" if doc_id else "")


def _blocks(text: str) -> list[tuple[str, int, str]]:
    """Split into ('heading', level, title) and ('para', 0, text) blocks; code fences stay intact."""
    blocks: list[tuple[str, int, str]] = []
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        if buf and any(s.strip() for s in buf):
            blocks.append(("para", 0, "\n".join(buf).strip("\n")))
        buf.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            buf.append(line)
            continue
        if in_fence:
            buf.append(line)
            continue
        h = _HEADING.match(line)
        if h:
            flush()
            blocks.append(("heading", len(h.group(1)), _ANCHOR.sub("", h.group(2)).strip()))
        elif not stripped:
            flush()
        else:
            buf.append(line)
    flush()
    return blocks


def _split_long(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max(1, max_words - overlap)
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), step) if words[i:i + max_words]]


def chunk_document(
    doc_id: str,
    title: str,
    body: str,
    max_words: int | None = None,
    min_words: int | None = None,
    overlap_words: int | None = None,
) -> list[Chunk]:
    """Heading-aware chunking: a chunk never crosses into a new section once it has at least
    `min_words`; long sections are split on paragraph boundaries with a word overlap."""
    max_words = max_words or settings.chunk_max_words
    min_words = min_words if min_words is not None else settings.chunk_min_words
    overlap_words = overlap_words if overlap_words is not None else settings.chunk_overlap_words

    pieces: list[tuple[str, str]] = []  # (section, text)
    path: list[tuple[int, str]] = []
    cur: list[str] = []
    cur_words = 0
    cur_section = ""

    def section_name() -> str:
        return " > ".join(t for _, t in path)

    def emit() -> None:
        nonlocal cur, cur_words
        text = "\n\n".join(cur).strip()
        if text:
            pieces.append((cur_section, text))
        cur, cur_words = [], 0

    for kind, level, content in _blocks(body):
        if kind == "heading":
            if cur_words >= min_words:
                emit()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, content))
            if not cur:
                cur_section = section_name()
            else:  # tiny previous section is merged forward; keep the heading text inline
                cur.append(content)
                cur_words += len(content.split())
            continue
        for part in _split_long(content, max_words, overlap_words):
            n = len(part.split())
            if cur and cur_words + n > max_words:
                tail = " ".join("\n\n".join(cur).split()[-overlap_words:]) if overlap_words else ""
                emit()
                cur_section = section_name()
                if tail and n + overlap_words <= max_words:
                    cur.append("... " + tail)
                    cur_words += overlap_words
            if not cur:
                cur_section = section_name()
            cur.append(part)
            cur_words += n
    emit()

    # fold very small trailing pieces into the previous chunk instead of indexing fragments
    merged: list[tuple[str, str]] = []
    for section, text in pieces:
        if merged and len(text.split()) < 15:
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n\n" + text)
        else:
            merged.append((section, text))
    pieces = merged

    url = url_for(doc_id)
    return [
        Chunk(
            chunk_id=f"{doc_id}#{i:03d}",
            doc_id=doc_id,
            url=url,
            title=title,
            section=section,
            text=text,
            n_words=len(text.split()),
        )
        for i, (section, text) in enumerate(pieces)
    ]


def iter_markdown_files(docs_root: Path) -> list[tuple[str, Path]]:
    out = []
    for p in sorted(docs_root.rglob("*.md")):
        rel = p.relative_to(docs_root).as_posix()
        if any(rel.startswith(ex) for ex in EXCLUDED_SUBTREES):
            continue
        out.append((rel, p))
    return out


def ingest(docs_root: Path | None = None, out_dir: Path | None = None, min_doc_words: int = 20) -> dict:
    docs_root = docs_root or settings.raw_dir / "content/en/docs"
    out_dir = out_dir or settings.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[Chunk] = []
    n_docs = n_skipped = 0
    seen: set[str] = set()
    for rel, path in iter_markdown_files(docs_root):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8", errors="replace"))
        text = clean_markdown(body)
        doc_id = doc_id_for(rel)
        if len(text.split()) < min_doc_words or doc_id in seen:
            n_skipped += 1
            continue
        seen.add(doc_id)
        title = str(meta.get("title") or meta.get("linkTitle") or doc_id.rsplit("/", 1)[-1].replace("-", " "))
        doc_chunks = chunk_document(doc_id, title, text)
        if doc_chunks:
            n_docs += 1
            chunks.extend(doc_chunks)

    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    manifest = {
        "corpus_repo": CORPUS_REPO,
        "corpus_commit": CORPUS_COMMIT,
        "excluded_subtrees": list(EXCLUDED_SUBTREES),
        "n_docs": n_docs,
        "n_docs_skipped": n_skipped,
        "n_chunks": len(chunks),
        "chunk_max_words": settings.chunk_max_words,
        "chunk_min_words": settings.chunk_min_words,
        "chunk_overlap_words": settings.chunk_overlap_words,
        "avg_chunk_words": round(sum(c.n_words for c in chunks) / max(1, len(chunks)), 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_chunks(path: Path | None = None) -> list[dict]:
    path = path or settings.processed_dir / "chunks.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    print(json.dumps(ingest(), indent=2))
