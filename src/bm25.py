"""First-principles Okapi BM25 lexical retrieval engine.

Implements BM25Okapi directly (no black-box library wrapper) with:
  - Technical-token-friendly tokenizer (preserves codes like SEV-1, AES-256, nx_live, v2)
  - Indexing of both section_title and chunk text
  - Configurable k1 (term-frequency saturation) and b (length normalization)
  - JSON index persistence and metadata filtering
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.models import Chunk, RetrievalResult

# Preserves identifiers such as "nx_live", "SEV-1", "aes-256", "2026", "401", "api/v2".
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*", re.IGNORECASE)

# Minimal stopword list to reduce noise while preserving domain numbers/acronyms.
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "in", "is", "it", "of", "on", "or", "that", "the", "this",
        "to", "was", "were", "will", "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized lexical terms suitable for BM25."""
    raw_tokens = TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        # Also emit split sub-tokens for hyphenated/underscored identifiers (e.g., SEV-1 -> sev, 1).
        if any(sep in tok for sep in ("-", "_", "/")):
            for part in re.split(r"[-_/]", tok):
                if part and part not in STOPWORDS:
                    tokens.append(part)
    return tokens


def _matches_filters(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if key == "source_file" and chunk.source_file != expected:
            return False
        elif key == "doc_type" and chunk.doc_type != expected:
            return False
        elif key not in {"source_file", "doc_type"} and chunk.metadata.get(key) != expected:
            return False
    return True


class BM25Retriever:
    """In-memory Okapi BM25 index with JSON save/load support."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must be >= 0.")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be between 0.0 and 1.0.")
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._doc_term_freqs: list[dict[str, int]] = []
        self._doc_lengths: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0

    def index(self, chunks: list[Chunk]) -> None:
        """Build the inverted document statistics over the supplied chunks."""
        self._chunks = list(chunks)
        self._doc_term_freqs = []
        self._doc_lengths = []
        doc_freqs: Counter[str] = Counter()

        for chunk in self._chunks:
            # Include section_title so heading terms boost exact lexical matches.
            tokens = tokenize(f"{chunk.section_title} {chunk.text}")
            tf = Counter(tokens)
            self._doc_term_freqs.append(dict(tf))
            self._doc_lengths.append(len(tokens))
            for term in tf:
                doc_freqs[term] += 1

        n_docs = len(self._chunks)
        self._avgdl = (sum(self._doc_lengths) / n_docs) if n_docs > 0 else 0.0
        # Standard Lucene/BM25Okapi non-negative IDF variant: ln((N - df + 0.5)/(df + 0.5) + 1).
        self._idf = {
            term: math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            for term, df in doc_freqs.items()
        }

    def score_all(self, query: str) -> list[float]:
        """Compute BM25 scores for every indexed chunk."""
        if not self._chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return [0.0] * len(self._chunks)

        # Preserve unique query terms weighted by query multiplicity.
        scores = [0.0] * len(self._chunks)
        avgdl = self._avgdl if self._avgdl > 0 else 1.0

        for term in query_tokens:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for idx, (tf_map, dl) in enumerate(zip(self._doc_term_freqs, self._doc_lengths)):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        return scores

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievalResult]:
        """Return top_k chunks ranked by descending BM25 score."""
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not self._chunks or not query.strip():
            return []

        scores = self.score_all(query)
        candidates = [
            (idx, score)
            for idx, score in enumerate(scores)
            if score > min_score and _matches_filters(self._chunks[idx], filters)
        ]
        # Deterministic tie-break by chunk_id.
        candidates.sort(key=lambda item: (-item[1], self._chunks[item[0]].chunk_id))

        results: list[RetrievalResult] = []
        for rank, (idx, score) in enumerate(candidates[:top_k], start=1):
            results.append(
                RetrievalResult(
                    chunk=self._chunks[idx],
                    score=score,
                    rank=rank,
                    retriever="bm25",
                    metadata={"k1": self.k1, "b": self.b},
                )
            )
        return results

    def count(self) -> int:
        return len(self._chunks)

    def save(self, path: Path) -> None:
        """Persist BM25 index state and chunks to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "avgdl": self._avgdl,
            "idf": self._idf,
            "doc_lengths": self._doc_lengths,
            "doc_term_freqs": self._doc_term_freqs,
            "chunks": [c.to_dict() for c in self._chunks],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BM25Retriever:
        """Restore a persisted BM25Retriever from JSON."""
        if not path.exists():
            raise FileNotFoundError(f"BM25 index not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        instance = cls(k1=float(payload["k1"]), b=float(payload["b"]))
        instance._avgdl = float(payload["avgdl"])
        instance._idf = {k: float(v) for k, v in payload["idf"].items()}
        instance._doc_lengths = [int(x) for x in payload["doc_lengths"]]
        instance._doc_term_freqs = [
            {k: int(v) for k, v in tf.items()} for tf in payload["doc_term_freqs"]
        ]
        instance._chunks = [Chunk.from_dict(item) for item in payload["chunks"]]
        return instance
