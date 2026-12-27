"""Unified retriever orchestrating Dense, BM25, Hybrid (RRF), and Hybrid + Rerank."""

from __future__ import annotations

from typing import Any

from src.bm25 import BM25Retriever
from src.embeddings import EmbeddingProvider
from src.models import RetrievalResult
from src.reranker import Reranker
from src.rrf import reciprocal_rank_fusion
from src.vector_store import VectorStore

VALID_MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


class HybridRetriever:
    """Coordinates dense vector search, BM25 lexical search, RRF fusion, and reranking."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        reranker: Reranker | None = None,
        dense_top_k: int = 10,
        bm25_top_k: int = 10,
        rrf_k: int = 60,
        rerank_candidates: int = 10,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.reranker = reranker
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.rrf_k = rrf_k
        self.rerank_candidates = rerank_candidates

    def retrieve_dense(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        query_vec = self.embedder.embed_query(query)
        return self.vector_store.search(query_vec, top_k=top_k, filters=filters)

    def retrieve_bm25(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        return self.bm25_retriever.search(query, top_k=top_k, filters=filters)

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        weights: dict[str, float] | None = None,
    ) -> list[RetrievalResult]:
        dense_results = self.retrieve_dense(
            query, top_k=max(self.dense_top_k, top_k), filters=filters
        )
        bm25_results = self.retrieve_bm25(
            query, top_k=max(self.bm25_top_k, top_k), filters=filters
        )
        return reciprocal_rank_fusion(
            {"dense": dense_results, "bm25": bm25_results},
            k=self.rrf_k,
            weights=weights,
            top_k=top_k,
        )

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        weights: dict[str, float] | None = None,
    ) -> list[RetrievalResult]:
        """Run retrieval using the requested mode: dense | bm25 | hybrid | hybrid_rerank."""
        normalized_mode = mode.strip().lower()
        if normalized_mode not in VALID_MODES:
            raise ValueError(
                f"Invalid retrieval mode {mode!r}. Expected one of {VALID_MODES}."
            )
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if normalized_mode == "dense":
            return self.retrieve_dense(query, top_k=top_k, filters=filters)
        if normalized_mode == "bm25":
            return self.retrieve_bm25(query, top_k=top_k, filters=filters)
        if normalized_mode == "hybrid":
            return self.retrieve_hybrid(
                query, top_k=top_k, filters=filters, weights=weights
            )

        # hybrid_rerank
        candidate_k = max(self.rerank_candidates, top_k)
        fused = self.retrieve_hybrid(
            query, top_k=candidate_k, filters=filters, weights=weights
        )
        if self.reranker is None:
            return fused[:top_k]
        return self.reranker.rerank(query, fused, top_k=top_k)
