"""Unit tests for reranking module."""

from src.models import Chunk, RetrievalResult
from src.reranker import NoOpReranker, TokenOverlapReranker


def test_token_overlap_reranker_promotes_exact_phrase_match():
    cands = [
        RetrievalResult(
            chunk=Chunk("c1", "a.md", None, "Travel Policy", 0, "General travel notes about hotels and taxis."),
            score=0.032,
            rank=1,
            retriever="rrf",
        ),
        RetrievalResult(
            chunk=Chunk("c2", "b.md", None, "Meal Limits", 1, "Dinner reimbursement limit for Tier 1 cities is $65."),
            score=0.030,
            rank=2,
            retriever="rrf",
        ),
    ]
    reranker = TokenOverlapReranker()
    out = reranker.rerank("dinner reimbursement limit Tier 1", cands, top_k=2)
    assert out[0].chunk.chunk_id == "c2"
    assert out[0].metadata["prior_rank"] == 2
    assert out[0].rank == 1


def test_noop_reranker_preserves_order_and_top_k():
    cands = [
        RetrievalResult(Chunk(f"c{i}", "a.md", None, "T", i, "x"), 1.0 / i, i, "rrf")
        for i in range(1, 5)
    ]
    out = NoOpReranker().rerank("q", cands, top_k=2)
    assert [r.chunk.chunk_id for r in out] == ["c1", "c2"]
