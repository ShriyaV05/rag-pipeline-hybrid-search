"""Reciprocal Rank Fusion (RRF) for combining heterogeneous ranked lists.

Why RRF?
Dense cosine similarity scores (bounded in [-1, 1]) and BM25 scores (unbounded
positive) live on incompatible scales. RRF merges lists using rank positions:

    RRF_score(d) = sum_{r in retrievers} (weight_r / (k + rank_r(d)))

A higher `k` (commonly 60) dampens the advantage of being ranked #1 in a single
list so documents consistently appearing high in multiple retrievers rise to the top.
"""

from __future__ import annotations

from collections.abc import Mapping

from src.models import Chunk, RetrievalResult


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, list[RetrievalResult]],
    k: int = 60,
    weights: Mapping[str, float] | None = None,
    top_k: int | None = None,
) -> list[RetrievalResult]:
    """Fuse multiple ranked retrieval result lists using Reciprocal Rank Fusion."""
    if k <= 0:
        raise ValueError("RRF smoothing constant k must be positive.")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive when provided.")

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}
    provenance: dict[str, dict[str, dict[str, float | int]]] = {}

    for retriever_name, results in ranked_lists.items():
        weight = float(weights.get(retriever_name, 1.0)) if weights else 1.0
        if weight < 0:
            raise ValueError(f"Weight for retriever {retriever_name!r} must be non-negative.")
        if weight == 0.0:
            continue

        # Deduplicate chunk_ids within a single retriever list, keeping its best rank.
        seen_in_list: set[str] = set()
        for idx, item in enumerate(results, start=1):
            cid = item.chunk.chunk_id
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)

            rank = item.rank if item.rank > 0 else idx
            contribution = weight / (k + rank)
            scores[cid] = scores.get(cid, 0.0) + contribution
            chunks_by_id[cid] = item.chunk
            provenance.setdefault(cid, {})[retriever_name] = {
                "rank": rank,
                "raw_score": round(item.score, 6),
                "rrf_contribution": round(contribution, 6),
            }

    # Sort descending by fused score, then by number of contributing retrievers, then chunk_id.
    ordered_ids = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], -len(provenance[cid]), cid),
    )
    if top_k is not None:
        ordered_ids = ordered_ids[:top_k]

    fused_results: list[RetrievalResult] = []
    for new_rank, cid in enumerate(ordered_ids, start=1):
        fused_results.append(
            RetrievalResult(
                chunk=chunks_by_id[cid],
                score=scores[cid],
                rank=new_rank,
                retriever="rrf",
                metadata={
                    "rrf_k": k,
                    "source_count": len(provenance[cid]),
                    "fusion_sources": provenance[cid],
                },
            )
        )
    return fused_results
