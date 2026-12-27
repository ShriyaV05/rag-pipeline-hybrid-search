"""Unit tests for Reciprocal Rank Fusion (RRF)."""

import math

import pytest

from src.models import Chunk, RetrievalResult
from src.rrf import reciprocal_rank_fusion


def _res(cid: str, rank: int, score: float, retriever: str) -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(cid, f"{cid}.md", None, "Title", 0, f"text for {cid}"),
        score=score,
        rank=rank,
        retriever=retriever,
    )


def test_rrf_boosts_consensus_document():
    dense = [_res("a", 1, 0.92, "dense"), _res("b", 2, 0.85, "dense")]
    bm25 = [_res("b", 1, 14.5, "bm25"), _res("c", 2, 9.2, "bm25")]

    fused = reciprocal_rank_fusion({"dense": dense, "bm25": bm25}, k=60)
    assert fused[0].chunk.chunk_id == "b"
    expected_b = (1.0 / 62.0) + (1.0 / 61.0)
    assert math.isclose(fused[0].score, expected_b, rel_tol=1e-6)
    assert fused[0].metadata["source_count"] == 2
    assert set(fused[0].metadata["fusion_sources"].keys()) == {"dense", "bm25"}


def test_rrf_deduplicates_within_single_list():
    dense = [_res("a", 1, 0.9, "dense"), _res("a", 2, 0.8, "dense")]
    fused = reciprocal_rank_fusion({"dense": dense}, k=60)
    assert len(fused) == 1
    assert math.isclose(fused[0].score, 1.0 / 61.0, rel_tol=1e-6)


def test_rrf_invalid_params():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({}, k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"dense": []}, k=60, weights={"dense": -1.0})
