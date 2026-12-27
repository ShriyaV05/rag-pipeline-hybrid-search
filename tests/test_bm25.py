"""Unit tests for Okapi BM25 lexical retrieval."""

from pathlib import Path

from src.bm25 import BM25Retriever, tokenize
from src.models import Chunk


def test_tokenizer_preserves_technical_identifiers():
    tokens = tokenize("SEV-1 breach uses AES-256 and nx_live_token")
    assert "sev-1" in tokens
    assert "sev" in tokens
    assert "aes-256" in tokens
    assert "nx_live_token" in tokens


def test_bm25_ranks_exact_match_first_and_persists(tmp_path: Path):
    chunks = [
        Chunk("c1", "sec.md", None, "Encryption", 0, "All confidential data uses AES-256 encryption at rest."),
        Chunk("c2", "hr.md", None, "Annual Leave", 0, "Employees receive 22 paid working days per year."),
        Chunk("c3", "api.md", None, "Errors", 0, "Error code auth_invalid_token returns HTTP 401."),
    ]
    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.index(chunks)

    res = bm25.search("auth_invalid_token 401", top_k=2)
    assert res and res[0].chunk.chunk_id == "c3"
    assert res[0].score > 0.0

    # No matching terms -> empty result list
    assert bm25.search("quantum blockchain unicorn", top_k=5) == []

    # Save & reload
    index_path = tmp_path / "bm25.json"
    bm25.save(index_path)
    loaded = BM25Retriever.load(index_path)
    res2 = loaded.search("AES-256 encryption", top_k=1)
    assert res2[0].chunk.chunk_id == "c1"
