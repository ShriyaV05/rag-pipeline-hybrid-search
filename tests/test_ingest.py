"""Unit tests for multi-format document ingestion and structure-aware chunking."""

from pathlib import Path

import pytest

from src.ingest import (
    build_chunks_for_document,
    chunk_section,
    export_chunks_jsonl,
    ingest_directory,
    load_chunks_jsonl,
    parse_markdown_sections,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def test_markdown_code_fence_comments_not_headings():
    md = (
        "# API\n\n"
        "## Auth\n\n"
        "```bash\n"
        "# This is a bash comment, NOT a heading\n"
        "curl https://example.com\n"
        "```\n"
    )
    sections = parse_markdown_sections(md)
    assert len(sections) == 1
    assert sections[0]["section_title"] == "API > Auth"
    assert "# This is a bash comment, NOT a heading" in sections[0]["content"]


def test_chunk_section_long_and_unbroken_token():
    long_text = (
        "First sentence explains policy limits clearly. " * 12
        + "\n\n"
        + "X" * 350
    )
    chunks = chunk_section(long_text, max_chars=200, overlap_chars=40)
    assert len(chunks) > 4
    assert all(len(c) <= 200 for c in chunks)
    joined = "".join(chunks)
    assert "X" * 100 in joined


def test_chunk_section_validation_errors():
    with pytest.raises(ValueError):
        chunk_section("abc", max_chars=0)
    with pytest.raises(ValueError):
        chunk_section("abc", max_chars=100, overlap_chars=100)


def test_empty_and_whitespace_documents(tmp_path: Path):
    (tmp_path / "empty.md").write_text("", encoding="utf-8")
    (tmp_path / "spaces.md").write_text("\ufeff  \n\t\n", encoding="utf-8")
    (tmp_path / "headings.md").write_text("# Top\n\n## Sub\n", encoding="utf-8")
    (tmp_path / "ignored.xyz").write_text("unsupported", encoding="utf-8")
    out = tmp_path / "chunks.jsonl"
    doc_count, chunks = ingest_directory(tmp_path, out)
    assert doc_count == 3
    assert chunks == []
    assert out.exists()


def test_html_docx_pdf_and_markdown_ingestion():
    md_chunks = build_chunks_for_document(DATA_DIR / "hr_policy.md")
    html_chunks = build_chunks_for_document(DATA_DIR / "onboarding_handbook.html")
    docx_chunks = build_chunks_for_document(DATA_DIR / "vendor_security_faq.docx")
    pdf_chunks = build_chunks_for_document(DATA_DIR / "incident_playbook.pdf")

    assert md_chunks and md_chunks[0]["doc_type"] == "markdown"
    assert md_chunks[0]["page_number"] is None

    assert html_chunks and html_chunks[0]["doc_type"] == "html"
    html_text = "\n".join(c["text"] for c in html_chunks)
    assert "90%" in html_text
    assert "Internal Documentation — Do Not Distribute Externally." not in html_text  # footer stripped

    assert docx_chunks and docx_chunks[0]["doc_type"] == "docx"
    docx_text = "\n".join(c["text"] for c in docx_chunks)
    assert "CREST-certified" in docx_text
    assert "Amazon Web Services" in docx_text

    assert pdf_chunks and pdf_chunks[0]["doc_type"] == "pdf"
    pages = {c["page_number"] for c in pdf_chunks}
    assert pages == {1, 2}
    pdf_text = "\n".join(c["text"] for c in pdf_chunks)
    assert "RTO" in pdf_text and "Post-Incident Review" in pdf_text


def test_jsonl_roundtrip(tmp_path: Path):
    chunks = build_chunks_for_document(DATA_DIR / "reimbursement.md")
    out = tmp_path / "roundtrip.jsonl"
    export_chunks_jsonl(chunks, out)
    loaded = load_chunks_jsonl(out)
    assert len(loaded) == len(chunks)
    assert loaded[0].chunk_id == chunks[0]["chunk_id"]
    assert loaded[0].source_file == "reimbursement.md"
