"""Reranking abstraction with Cross-Encoder and lightweight offline baseline."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from src.config import Settings
from src.logger import get_logger
from src.models import RetrievalResult

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*", re.IGNORECASE)
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "do", "does",
        "for", "from", "how", "in", "is", "it", "many", "much", "of", "on", "or",
        "that", "the", "this", "to", "what", "when", "where", "which", "who", "with",
    }
)

logger = get_logger("reranker")


def _content_tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class Reranker(ABC):
    """Abstract base class for second-stage passage rerankers."""

    provider_name: str
    model_name: str

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Score and re-order candidate passages for a query."""


class CrossEncoderReranker(Reranker):
    """Neural cross-encoder reranker via sentence-transformers.

    Unlike bi-encoders (which encode query and document independently), a cross-encoder
    processes `(query, passage)` jointly through full cross-attention, capturing nuanced
    relevance signals at the cost of higher per-candidate latency.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Install optional ML dependencies "
                "or set RERANKER_PROVIDER=token-overlap / none."
            ) from exc

        logger.info("Loading CrossEncoder model: %s", model_name)
        self._model = CrossEncoder(model_name)
        self.provider_name = "cross-encoder"
        self.model_name = model_name

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not candidates:
            return []

        pairs = [(query, f"{c.chunk.section_title}\n{c.chunk.text}") for c in candidates]
        scores = self._model.predict(pairs, show_progress_bar=False)

        scored = [
            (cand, float(score))
            for cand, score in zip(candidates, scores)
        ]
        scored.sort(key=lambda item: (-item[1], item[0].rank, item[0].chunk.chunk_id))

        results: list[RetrievalResult] = []
        for new_rank, (cand, score) in enumerate(scored[:top_k], start=1):
            meta = dict(cand.metadata)
            meta["prior_rank"] = cand.rank
            meta["prior_score"] = round(cand.score, 6)
            meta["reranker"] = self.provider_name
            meta["reranker_model"] = self.model_name
            results.append(
                RetrievalResult(
                    chunk=cand.chunk,
                    score=score,
                    rank=new_rank,
                    retriever="rerank",
                    metadata=meta,
                )
            )
        return results


class TokenOverlapReranker(Reranker):
    """Lightweight non-neural reranking baseline for offline testing.

    Combines:
      1. Query token coverage in chunk text (0.50 weight)
      2. Query bigram / exact-phrase match bonus (0.20 weight)
      3. Heading title match ratio (0.15 weight)
      4. Prior reciprocal-rank tie-breaker (0.15 weight)

    NOTE: This is a transparent heuristic baseline—NOT a neural cross-encoder.
    Use RERANKER_PROVIDER=cross-encoder for production semantic reranking.
    """

    def __init__(self) -> None:
        self.provider_name = "token-overlap"
        self.model_name = "lexical-overlap-heading-baseline-v1"

    def _score_pair(self, query_tokens: list[str], candidate: RetrievalResult) -> float:
        if not query_tokens:
            return 0.0

        q_set = set(query_tokens)
        doc_tokens = _content_tokens(candidate.chunk.text)
        doc_set = set(doc_tokens)
        title_set = set(_content_tokens(candidate.chunk.section_title))

        # 1. Exact term coverage in body + title
        body_cov = len(q_set & doc_set) / len(q_set)
        title_cov = len(q_set & title_set) / len(q_set)

        # 2. Bigram adjacency match (rewards phrase proximity)
        if len(query_tokens) >= 2:
            q_bigrams = {
                (query_tokens[i], query_tokens[i + 1]) for i in range(len(query_tokens) - 1)
            }
            full_tokens = _content_tokens(
                f"{candidate.chunk.section_title} {candidate.chunk.text}"
            )
            doc_bigrams = {
                (full_tokens[i], full_tokens[i + 1]) for i in range(len(full_tokens) - 1)
            }
            bigram_cov = len(q_bigrams & doc_bigrams) / len(q_bigrams)
        else:
            bigram_cov = body_cov

        # 3. Prior rank contribution (smoothly breaks ties using RRF order)
        prior_rank_score = 1.0 / (1.0 + max(candidate.rank - 1, 0))

        return (
            0.50 * body_cov
            + 0.20 * bigram_cov
            + 0.15 * title_cov
            + 0.15 * prior_rank_score
        )

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not candidates:
            return []

        q_tokens = _content_tokens(query)
        scored = [(cand, self._score_pair(q_tokens, cand)) for cand in candidates]
        scored.sort(key=lambda item: (-item[1], item[0].rank, item[0].chunk.chunk_id))

        results: list[RetrievalResult] = []
        for new_rank, (cand, score) in enumerate(scored[:top_k], start=1):
            meta = dict(cand.metadata)
            meta["prior_rank"] = cand.rank
            meta["prior_score"] = round(cand.score, 6)
            meta["reranker"] = self.provider_name
            meta["reranker_model"] = self.model_name
            results.append(
                RetrievalResult(
                    chunk=cand.chunk,
                    score=score,
                    rank=new_rank,
                    retriever="rerank",
                    metadata=meta,
                )
            )
        return results


class NoOpReranker(Reranker):
    """Pass-through reranker when reranking is disabled."""

    def __init__(self) -> None:
        self.provider_name = "none"
        self.model_name = "disabled"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        return candidates[:top_k]


def create_reranker(settings: Settings) -> Reranker:
    """Instantiate the configured Reranker from Settings."""
    provider = settings.reranker_provider
    if provider == "cross-encoder":
        return CrossEncoderReranker(model_name=settings.reranker_model)
    if provider == "token-overlap":
        return TokenOverlapReranker()
    if provider == "none":
        return NoOpReranker()
    raise ValueError(f"Unsupported reranker provider: {provider!r}")
