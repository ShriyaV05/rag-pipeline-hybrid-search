"""Unit tests for LocalNumpyVectorStore and PgVectorStore validation."""

from pathlib import Path

import numpy as np
import pytest

from src.embeddings import LocalHashEmbeddingProvider
from src.models import Chunk
from src.vector_store import LocalNumpyVectorStore, PgVectorStore


def _make_chunks() -> list[Chunk]:
    return [
        Chunk("doc_0000", "hr.md", None, "Annual Leave", 0, "Employees receive 22 annual leave days."),
        Chunk("doc_0001", "reimb.md", None, "Meals", 0, "Dinner reimbursement limit in London is $65."),
        Chunk("doc_0002", "sec.md", None, "MFA", 0, "Hardware FIDO2 YubiKey keys are mandatory."),
    ]


def test_local_vector_store_upsert_search_persist_and_filter(tmp_path: Path):
    embedder = LocalHashEmbeddingProvider(dimension=128)
    chunks = _make_chunks()
    vecs = embedder.embed_texts([c.text for c in chunks])

    idx_path = tmp_path / "vec.npz"
    meta_path = tmp_path / "meta.json"
    store = LocalNumpyVectorStore(idx_path, meta_path)
    assert store.upsert(chunks, vecs) == 3
    assert store.count() == 3

    # Reload from disk and verify identical search
    reloaded = LocalNumpyVectorStore(idx_path, meta_path)
    q = embedder.embed_query("London dinner reimbursement limit")
    results = reloaded.search(q, top_k=2)
    assert results[0].chunk.chunk_id == "doc_0001"
    assert results[0].rank == 1

    # Equality metadata filter
    filtered = reloaded.search(q, top_k=2, filters={"source_file": "hr.md"})
    assert len(filtered) == 1
    assert filtered[0].chunk.source_file == "hr.md"

    # Delete all
    reloaded.delete_all()
    assert reloaded.count() == 0
    assert not idx_path.exists()


def test_local_vector_store_dimension_mismatch(tmp_path: Path):
    store = LocalNumpyVectorStore(tmp_path / "v.npz", tmp_path / "m.json")
    chunks = _make_chunks()[:1]
    store.upsert(chunks, np.ones((1, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="dimension mismatch"):
        store.upsert(chunks, np.ones((1, 32), dtype=np.float32))


def test_pgvector_store_requires_database_url():
    with pytest.raises(ValueError, match="DATABASE_URL"):
        PgVectorStore(database_url="", embedding_dim=384)


def test_pgvector_store_validates_dimension():
    store = PgVectorStore(database_url="postgresql://user:pass@localhost/db", embedding_dim=384)
    chunk = _make_chunks()[:1]
    with pytest.raises(ValueError, match="dimension"):
        store.upsert(chunk, np.ones((1, 128), dtype=np.float32))
    with pytest.raises(ValueError, match="dim"):
        store.search(np.ones((128,), dtype=np.float32), top_k=5)
