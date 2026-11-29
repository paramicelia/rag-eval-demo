from src.ingest import chunk_document, clean_markdown, doc_id_for, parse_front_matter, url_for


def test_front_matter_is_parsed_and_removed():
    meta, body = parse_front_matter("---\ntitle: Pods\nweight: 10\n---\n\nHello world\n")
    assert meta["title"] == "Pods"
    assert body.strip() == "Hello world"


def test_front_matter_missing_or_broken_is_tolerated():
    assert parse_front_matter("no front matter") == ({}, "no front matter")
    meta, _ = parse_front_matter("---\n: : :\n  - [\n---\nbody\n")
    assert meta == {}


def test_glossary_tooltip_keeps_the_noun():
    src = 'A {{< glossary_tooltip text="Pod" term_id="pod" >}} runs on a {{< glossary_tooltip term_id="node" >}}.'
    out = clean_markdown(src)
    assert out == "A Pod runs on a node."


def test_note_and_feature_state_shortcodes():
    src = '{{< feature-state for_k8s_version="v1.25" state="stable" >}}\n\n{{< note >}}\nBe careful.\n{{< /note >}}'
    out = clean_markdown(src)
    assert "FEATURE STATE: Kubernetes v1.25 [stable]" in out
    assert "Note:" in out and "Be careful." in out
    assert "{{" not in out


def test_heading_shortcode_links_comments_and_html():
    src = (
        '## {{% heading "prerequisites" %}}\n\n<!-- overview -->\n'
        'See [the docs]({{< ref "/docs/concepts/" >}}) and [kubectl](/docs/reference/kubectl/).<br>\n'
        "Use `<pod-name>` as a placeholder. ![img](/images/x.png)"
    )
    out = clean_markdown(src)
    assert out.startswith("## Before you begin")
    assert "See the docs and kubectl." in out
    assert "overview" not in out and "images/x.png" not in out
    assert "<pod-name>" in out  # placeholders in angle brackets are not HTML and must survive


def test_closing_shortcode_with_slash_first_and_escaped_examples():
    out = clean_markdown("{{< note >}}\nMind the gap.\n{{</ note >}}\n\nWrite `{{</* figure */>}}` in docs.")
    assert "Mind the gap." in out and "{{</ note" not in out
    assert "{{</* figure */>}}" in out  # escaped shortcode examples are real content


def test_mermaid_blocks_are_dropped():
    out = clean_markdown("before\n\n{{< mermaid >}}\ngraph TD; A-->B;\n{{< /mermaid >}}\n\nafter")
    assert "graph TD" not in out and "before" in out and "after" in out


def test_doc_id_and_url():
    assert doc_id_for("concepts/workloads/pods/_index.md") == "concepts/workloads/pods"
    assert doc_id_for("tasks/tools/install-kubectl-linux.md") == "tasks/tools/install-kubectl-linux"
    assert url_for("concepts/workloads/pods") == "https://kubernetes.io/docs/concepts/workloads/pods/"


def test_chunk_ids_are_doc_relative_and_stable():
    body = "Intro paragraph. " * 30 + "\n\n## Details\n\n" + "Detail sentence. " * 30
    a = chunk_document("concepts/x", "X", body)
    b = chunk_document("concepts/x", "X", body)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert a[0].chunk_id == "concepts/x#000" and a[1].chunk_id == "concepts/x#001"
    assert a[0].section == "" and a[1].section == "Details"
    assert a[0].url == "https://kubernetes.io/docs/concepts/x/"


def test_chunks_respect_max_words_and_overlap():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 58 for i in range(12))
    chunks = chunk_document("d", "T", body, max_words=120, min_words=20, overlap_words=20)
    assert len(chunks) > 3
    assert all(c.n_words <= 125 for c in chunks)
    assert chunks[1].text.startswith("... ")  # overlap marker carried from the previous chunk


def test_long_single_paragraph_is_split_and_code_fence_kept_together():
    body = "word " * 500 + "\n\n```yaml\napiVersion: v1\n\nkind: Pod\n```"
    chunks = chunk_document("d", "T", body, max_words=100, min_words=20, overlap_words=10)
    assert len(chunks) >= 5
    assert any("apiVersion: v1\n\nkind: Pod" in c.text for c in chunks)


def test_tiny_sections_are_merged_forward():
    body = "## A\n\nshort.\n\n## B\n\n" + "long text " * 40
    chunks = chunk_document("d", "T", body)
    assert len(chunks) == 1
    assert "short." in chunks[0].text and "B" in chunks[0].text
