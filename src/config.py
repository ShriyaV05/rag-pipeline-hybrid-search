"""Centralized environment-driven configuration for the Hybrid RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}.") from exc


def _get_env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(slots=True)
class Settings:
    """All runtime configuration resolved from environment variables / .env."""

    # Paths
    data_dir: Path = PROJECT_ROOT / "data"
    chunks_path: Path = PROJECT_ROOT / "chunks.jsonl"
    vector_index_path: Path = PROJECT_ROOT / "artifacts" / "local_vector_store.npz"
    vector_meta_path: Path = PROJECT_ROOT / "artifacts" / "local_vector_meta.json"
    bm25_index_path: Path = PROJECT_ROOT / "artifacts" / "bm25_index.json"
    eval_cases_path: Path = PROJECT_ROOT / "eval" / "test_cases.json"
    eval_results_dir: Path = PROJECT_ROOT / "eval" / "results"

    # Ingestion & chunking
    max_chars: int = 1000
    overlap_chars: int = 150

    # Database / vector store
    vector_store_backend: str = "pgvector"  # pgvector | local
    database_url: str = ""
    pg_embedding_dim: int = 384

    # Embeddings
    embedding_provider: str = "sentence-transformers"  # sentence-transformers | ollama | openai | local-hash
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 32

    # BM25
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # Retrieval & RRF
    dense_top_k: int = 10
    bm25_top_k: int = 10
    rrf_k: int = 60
    rerank_candidates: int = 10
    final_top_k: int = 5

    # Reranker
    reranker_provider: str = "cross-encoder"  # cross-encoder | token-overlap | none
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM
    llm_provider: str = "ollama"  # ollama | openai | extractive
    llm_model: str = "llama3.2:3b"
    llm_temperature: float = 0.0
    llm_timeout_seconds: int = 60

    # Ollama endpoint (local, free)
    ollama_base_url: str = "http://localhost:11434"

    # Optional OpenAI-compatible endpoint (works with OpenAI, Groq, vLLM, LM Studio)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    # Ragas evaluation (uses configured LLM + embedding provider by default)
    ragas_llm_model: str = ""
    ragas_embedding_model: str = ""

    # Logging
    log_level: str = "INFO"

    def validate(self) -> None:
        """Validate numeric ranges and required settings for selected backends."""
        if self.max_chars <= 0:
            raise ValueError("MAX_CHARS must be > 0.")
        if not (0 <= self.overlap_chars < self.max_chars):
            raise ValueError("OVERLAP_CHARS must satisfy 0 <= OVERLAP_CHARS < MAX_CHARS.")
        if self.embedding_dim <= 0:
            raise ValueError("EMBEDDING_DIM must be > 0.")
        if self.bm25_k1 < 0:
            raise ValueError("BM25_K1 must be >= 0.")
        if not (0.0 <= self.bm25_b <= 1.0):
            raise ValueError("BM25_B must be between 0.0 and 1.0.")
        if self.rrf_k <= 0:
            raise ValueError("RRF_K must be > 0.")
        if self.final_top_k <= 0:
            raise ValueError("FINAL_TOP_K must be > 0.")
        if self.vector_store_backend not in {"pgvector", "local"}:
            raise ValueError(
                f"Unsupported VECTOR_STORE_BACKEND={self.vector_store_backend!r}. Use 'pgvector' or 'local'."
            )
        if self.embedding_provider not in {
            "sentence-transformers",
            "ollama",
            "openai",
            "local-hash",
        }:
            raise ValueError(f"Unsupported EMBEDDING_PROVIDER={self.embedding_provider!r}.")
        if self.reranker_provider not in {"cross-encoder", "token-overlap", "none"}:
            raise ValueError(f"Unsupported RERANKER_PROVIDER={self.reranker_provider!r}.")
        if self.llm_provider not in {"ollama", "openai", "extractive"}:
            raise ValueError(f"Unsupported LLM_PROVIDER={self.llm_provider!r}.")


def load_settings(env_file: Path | None = None) -> Settings:
    """Load Settings from .env (if present) and environment variables."""
    target_env = env_file or (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    embedding_dim = _get_env_int("EMBEDDING_DIM", 384)
    settings = Settings(
        data_dir=_get_env_path("DATA_DIR", PROJECT_ROOT / "data"),
        chunks_path=_get_env_path("CHUNKS_PATH", PROJECT_ROOT / "chunks.jsonl"),
        vector_index_path=_get_env_path(
            "VECTOR_INDEX_PATH", PROJECT_ROOT / "artifacts" / "local_vector_store.npz"
        ),
        vector_meta_path=_get_env_path(
            "VECTOR_META_PATH", PROJECT_ROOT / "artifacts" / "local_vector_meta.json"
        ),
        bm25_index_path=_get_env_path(
            "BM25_INDEX_PATH", PROJECT_ROOT / "artifacts" / "bm25_index.json"
        ),
        eval_cases_path=_get_env_path(
            "EVAL_CASES_PATH", PROJECT_ROOT / "eval" / "test_cases.json"
        ),
        eval_results_dir=_get_env_path(
            "EVAL_RESULTS_DIR", PROJECT_ROOT / "eval" / "results"
        ),
        max_chars=_get_env_int("MAX_CHARS", 1000),
        overlap_chars=_get_env_int("OVERLAP_CHARS", 150),
        vector_store_backend=os.getenv("VECTOR_STORE_BACKEND", "pgvector").strip().lower(),
        database_url=os.getenv("DATABASE_URL", "").strip(),
        pg_embedding_dim=_get_env_int("PG_EMBEDDING_DIM", embedding_dim),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
        .strip()
        .lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip(),
        embedding_dim=embedding_dim,
        embedding_batch_size=_get_env_int("EMBEDDING_BATCH_SIZE", 32),
        bm25_k1=_get_env_float("BM25_K1", 1.5),
        bm25_b=_get_env_float("BM25_B", 0.75),
        dense_top_k=_get_env_int("DENSE_TOP_K", 10),
        bm25_top_k=_get_env_int("BM25_TOP_K", 10),
        rrf_k=_get_env_int("RRF_K", 60),
        rerank_candidates=_get_env_int("RERANK_CANDIDATES", 10),
        final_top_k=_get_env_int("FINAL_TOP_K", 5),
        reranker_provider=os.getenv("RERANKER_PROVIDER", "cross-encoder").strip().lower(),
        reranker_model=os.getenv(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ).strip(),
        llm_provider=os.getenv("LLM_PROVIDER", "ollama").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "llama3.2:3b").strip(),
        llm_temperature=_get_env_float("LLM_TEMPERATURE", 0.0),
        llm_timeout_seconds=_get_env_int("LLM_TIMEOUT_SECONDS", 60),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        .strip()
        .rstrip("/"),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        .strip()
        .rstrip("/"),
        ragas_llm_model=os.getenv("RAGAS_LLM_MODEL", "").strip(),
        ragas_embedding_model=os.getenv("RAGAS_EMBEDDING_MODEL", "").strip(),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )
    settings.validate()
    return settings
