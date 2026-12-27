"""Configurable embedding provider abstraction and implementations.

Supported providers:
  - sentence-transformers : Free local HuggingFace model (requires optional install + model download).
  - ollama                : Free local Ollama server (/api/embed).
  - openai                : Any OpenAI-compatible /embeddings API (OpenAI, vLLM, LM Studio, etc.).
  - local-hash            : Deterministic offline feature-hashing baseline (zero download; non-neural).
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import numpy as np
import requests

from src.config import Settings
from src.logger import get_logger

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*", re.IGNORECASE)
logger = get_logger("embeddings")


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize each row vector so dot product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return arr / safe_norms


class EmbeddingProvider(ABC):
    """Abstract base class for dense embedding generators."""

    provider_name: str
    model_name: str
    dimension: int

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return an (N, dimension) float32 array of L2-normalized embeddings."""

    def embed_query(self, query: str) -> np.ndarray:
        """Return a 1D (dimension,) float32 L2-normalized embedding for a query."""
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty.")
        return self.embed_texts([query])[0]


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """Deterministic signed feature-hashing embedding baseline (non-neural).

    Uses unigrams, bigrams, and character 3–5 n-grams projected into a fixed
    vector via BLAKE2b hashing, weighted by sublinear term frequency, then L2-normalized.

    This provider requires ZERO external downloads or API keys and is intended for
    offline testing, CI smoke tests, and verifying vector storage / cosine search mechanics.
    For true semantic retrieval, switch EMBEDDING_PROVIDER to `sentence-transformers` or `ollama`.
    """

    def __init__(self, dimension: int = 384, model_name: str = "blake2b-ngram-hash-v1") -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self.provider_name = "local-hash"
        self.model_name = model_name
        self.dimension = dimension

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, byteorder="big", signed=False)
        bucket = raw % self.dimension
        sign = 1.0 if (raw >> 63) == 0 else -1.0
        return bucket, sign

    def _vectorize(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = [t.lower() for t in TOKEN_RE.findall(text)]
        if not tokens:
            return vec

        feature_counts: dict[str, float] = {}
        # Word unigrams (strongest weight)
        for tok in tokens:
            key = f"w:{tok}"
            feature_counts[key] = feature_counts.get(key, 0.0) + 1.0
        # Word bigrams (captures short phrases like "meal limit" or "tier 1")
        for i in range(len(tokens) - 1):
            key = f"bg:{tokens[i]}_{tokens[i + 1]}"
            feature_counts[key] = feature_counts.get(key, 0.0) + 0.7
        # Character 4-grams (captures morphological variants like reimburs* / authent*)
        for tok in tokens:
            if len(tok) >= 4:
                padded = f"<{tok}>"
                for start in range(len(padded) - 3):
                    key = f"c4:{padded[start : start + 4]}"
                    feature_counts[key] = feature_counts.get(key, 0.0) + 0.25

        for feature, weight in feature_counts.items():
            bucket, sign = self._hash_feature(feature)
            vec[bucket] += sign * (1.0 + math.log(weight))

        return _l2_normalize(vec)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        rows = [self._vectorize(t) for t in texts]
        return np.vstack(rows).astype(np.float32)


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Local HuggingFace embedding provider powered by sentence-transformers."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        dimension: int | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Install optional ML dependencies "
                "or set EMBEDDING_PROVIDER=ollama / local-hash."
            ) from exc

        logger.info("Loading SentenceTransformer model: %s", model_name)
        self._model = SentenceTransformer(model_name)
        self.provider_name = "sentence-transformers"
        self.model_name = model_name
        self.batch_size = batch_size
        detected_dim = int(self._model.get_sentence_embedding_dimension())
        if dimension is not None and dimension != detected_dim:
            logger.warning(
                "Configured EMBEDDING_DIM=%d differs from model dimension=%d; using %d.",
                dimension,
                detected_dim,
                detected_dim,
            )
        self.dimension = detected_dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Local embedding provider calling Ollama's /api/embed endpoint."""

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        dimension: int = 768,
        timeout_seconds: int = 60,
    ) -> None:
        self.provider_name = "ollama"
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.dimension = dimension
        self.timeout_seconds = timeout_seconds

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        url = f"{self.base_url}/api/embed"
        try:
            response = requests.post(
                url,
                json={"model": self.model_name, "input": texts},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Failed to reach Ollama embeddings at {url}. "
                f"Ensure Ollama is running and model '{self.model_name}' is pulled."
            ) from exc

        embeddings = payload.get("embeddings")
        if not embeddings:
            raise ValueError(f"Ollama returned no embeddings: {payload}")
        arr = _l2_normalize(np.asarray(embeddings, dtype=np.float32))
        self.dimension = int(arr.shape[1])
        return arr


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """OpenAI-compatible /embeddings provider (OpenAI, Groq, vLLM, LM Studio)."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        dimension: int = 1536,
        batch_size: int = 32,
        timeout_seconds: int = 60,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        self.provider_name = "openai"
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.dimension = dimension
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        all_rows: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = requests.post(
                url,
                headers=headers,
                json={"model": self.model_name, "input": batch},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json().get("data", [])
            data_sorted = sorted(data, key=lambda item: item["index"])
            all_rows.extend(item["embedding"] for item in data_sorted)

        arr = _l2_normalize(np.asarray(all_rows, dtype=np.float32))
        self.dimension = int(arr.shape[1])
        return arr


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured EmbeddingProvider from Settings."""
    provider = settings.embedding_provider
    if provider == "sentence-transformers":
        return SentenceTransformerEmbeddingProvider(
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            dimension=settings.embedding_dim,
        )
    if provider == "ollama":
        return OllamaEmbeddingProvider(
            model_name=settings.embedding_model,
            base_url=settings.ollama_base_url,
            dimension=settings.embedding_dim,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if provider == "openai":
        return OpenAICompatibleEmbeddingProvider(
            model_name=settings.embedding_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            dimension=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if provider == "local-hash":
        return LocalHashEmbeddingProvider(dimension=settings.embedding_dim)
    raise ValueError(f"Unsupported embedding provider: {provider!r}")
