"""Vector storage abstraction with PostgreSQL + pgvector and offline NumPy backends."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from src.config import Settings
from src.logger import get_logger
from src.models import Chunk, RetrievalResult

logger = get_logger("vector_store")


def _matches_filters(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    """Check simple equality filters (source_file, doc_type, or chunk.metadata keys)."""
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


class VectorStore(ABC):
    """Abstract interface for dense vector storage and similarity search."""

    backend_name: str

    @abstractmethod
    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        """Insert or update chunks and their dense embeddings. Returns rows upserted."""

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Return top_k chunks ranked by descending cosine similarity."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored chunk vectors."""

    @abstractmethod
    def delete_all(self) -> None:
        """Remove all stored chunks and vectors."""


class LocalNumpyVectorStore(VectorStore):
    """Offline NumPy cosine-similarity vector store persisted to .npz + .json.

    Ideal for unit tests, CI, and environments without a running PostgreSQL server.
    Uses exact brute-force cosine similarity over L2-normalized vectors.
    """

    def __init__(self, index_path: Path, meta_path: Path) -> None:
        self.backend_name = "local-numpy"
        self.index_path = index_path
        self.meta_path = meta_path
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)

        if self.index_path.exists() and self.meta_path.exists():
            self.load()

    def _normalize(self, matrix: np.ndarray) -> np.ndarray:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.ndim == 1:
            norm = float(np.linalg.norm(arr))
            return arr / norm if norm > 0.0 else arr
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.where(norms == 0.0, 1.0, norms)

    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        vectors = self._normalize(embeddings)
        dim = int(vectors.shape[1])

        existing_map: dict[str, tuple[Chunk, np.ndarray]] = {}
        if self._chunks and self._vectors.size > 0:
            if self._vectors.shape[1] != dim:
                raise ValueError(
                    f"Embedding dimension mismatch: store has {self._vectors.shape[1]}, "
                    f"got {dim}. Rebuild or delete the local vector store first."
                )
            for chunk, vec in zip(self._chunks, self._vectors):
                existing_map[chunk.chunk_id] = (chunk, vec)

        for chunk, vec in zip(chunks, vectors):
            existing_map[chunk.chunk_id] = (chunk, vec)

        ordered_ids = sorted(existing_map.keys())
        self._chunks = [existing_map[cid][0] for cid in ordered_ids]
        self._vectors = np.vstack([existing_map[cid][1] for cid in ordered_ids]).astype(
            np.float32
        )
        self.save()
        return len(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not self._chunks or self._vectors.size == 0:
            return []

        q = self._normalize(query_embedding)
        if q.shape[0] != self._vectors.shape[1]:
            raise ValueError(
                f"Query embedding dim ({q.shape[0]}) != store dim ({self._vectors.shape[1]})."
            )

        # Cosine similarity over L2-normalized vectors is simply the dot product.
        scores = self._vectors @ q

        candidates = [
            (idx, float(scores[idx]))
            for idx, chunk in enumerate(self._chunks)
            if _matches_filters(chunk, filters)
        ]
        # Deterministic ordering: descending score, then ascending chunk_id.
        candidates.sort(key=lambda item: (-item[1], self._chunks[item[0]].chunk_id))

        results: list[RetrievalResult] = []
        for rank, (idx, score) in enumerate(candidates[:top_k], start=1):
            results.append(
                RetrievalResult(
                    chunk=self._chunks[idx],
                    score=score,
                    rank=rank,
                    retriever="dense",
                    metadata={"backend": self.backend_name},
                )
            )
        return results

    def count(self) -> int:
        return len(self._chunks)

    def delete_all(self) -> None:
        self._chunks = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        if self.index_path.exists():
            self.index_path.unlink()
        if self.meta_path.exists():
            self.meta_path.unlink()

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.index_path, vectors=self._vectors)
        self.meta_path.write_text(
            json.dumps([c.to_dict() for c in self._chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self) -> None:
        with np.load(self.index_path) as data:
            self._vectors = data["vectors"].astype(np.float32)
        raw_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self._chunks = [Chunk.from_dict(item) for item in raw_meta]


class PgVectorStore(VectorStore):
    """Production PostgreSQL + pgvector vector store using psycopg v3."""

    def __init__(self, database_url: str, embedding_dim: int = 384) -> None:
        if not database_url:
            raise ValueError(
                "DATABASE_URL is required when VECTOR_STORE_BACKEND=pgvector. "
                "Set it in .env or use VECTOR_STORE_BACKEND=local for offline runs."
            )
        self.backend_name = "pgvector"
        self.database_url = database_url
        self.embedding_dim = embedding_dim

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        arr = np.asarray(embeddings, dtype=np.float32)
        if int(arr.shape[1]) != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension ({arr.shape[1]}) does not match "
                f"PG_EMBEDDING_DIM ({self.embedding_dim})."
            )

        # Group counts by source document for the documents table.
        doc_counts: dict[tuple[str, str], int] = {}
        for chunk in chunks:
            key = (chunk.source_file, chunk.doc_type)
            doc_counts[key] = doc_counts.get(key, 0) + 1

        with self._connect() as conn:
            with conn.cursor() as cur:
                doc_id_map: dict[str, int] = {}
                for (source_file, doc_type), chunk_count in doc_counts.items():
                    cur.execute(
                        """
                        INSERT INTO documents (source_file, doc_type, chunk_count, ingested_at)
                        VALUES (%s, %s, %s, NOW())
                        ON CONFLICT (source_file) DO UPDATE SET
                            doc_type = EXCLUDED.doc_type,
                            chunk_count = EXCLUDED.chunk_count,
                            ingested_at = NOW()
                        RETURNING document_id;
                        """,
                        (source_file, doc_type, chunk_count),
                    )
                    doc_id_map[source_file] = int(cur.fetchone()[0])

                for chunk, vec in zip(chunks, arr):
                    cur.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, document_id, source_file, doc_type,
                            page_number, section_title, chunk_index,
                            content, metadata, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            document_id = EXCLUDED.document_id,
                            source_file = EXCLUDED.source_file,
                            doc_type = EXCLUDED.doc_type,
                            page_number = EXCLUDED.page_number,
                            section_title = EXCLUDED.section_title,
                            chunk_index = EXCLUDED.chunk_index,
                            content = EXCLUDED.content,
                            metadata = EXCLUDED.metadata,
                            embedding = EXCLUDED.embedding;
                        """,
                        (
                            chunk.chunk_id,
                            doc_id_map[chunk.source_file],
                            chunk.source_file,
                            chunk.doc_type,
                            chunk.page_number,
                            chunk.section_title,
                            chunk.chunk_index,
                            chunk.text,
                            json.dumps(chunk.metadata),
                            vec,
                        ),
                    )
            conn.commit()

        logger.info("Upserted %d chunk(s) into PostgreSQL + pgvector.", len(chunks))
        return len(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        vec = np.asarray(query_embedding, dtype=np.float32)
        if int(vec.shape[0]) != self.embedding_dim:
            raise ValueError(
                f"Query embedding dim ({vec.shape[0]}) != PG_EMBEDDING_DIM ({self.embedding_dim})."
            )

        where_clauses: list[str] = []
        params: list[Any] = [vec]

        if filters:
            for key, expected in filters.items():
                if key == "source_file":
                    where_clauses.append("source_file = %s")
                    params.append(expected)
                elif key == "doc_type":
                    where_clauses.append("doc_type = %s")
                    params.append(expected)
                else:
                    where_clauses.append("metadata ->> %s = %s")
                    params.extend([key, str(expected)])

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        # `<=>` is pgvector cosine distance; 1 - distance converts to cosine similarity.
        sql = f"""
            SELECT
                chunk_id, source_file, doc_type, page_number,
                section_title, chunk_index, content, metadata,
                1 - (embedding <=> %s) AS similarity
            FROM chunks
            {where_sql}
            ORDER BY embedding <=> %s ASC
            LIMIT %s;
        """
        params.extend([vec, top_k])

        results: list[RetrievalResult] = []
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        for rank, row in enumerate(rows, start=1):
            (
                chunk_id,
                source_file,
                doc_type,
                page_number,
                section_title,
                chunk_index,
                content,
                metadata,
                similarity,
            ) = row
            chunk = Chunk(
                chunk_id=chunk_id,
                source_file=source_file,
                doc_type=doc_type,
                page_number=page_number,
                section_title=section_title,
                chunk_index=int(chunk_index),
                text=content,
                metadata=dict(metadata or {}),
            )
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=float(similarity),
                    rank=rank,
                    retriever="dense",
                    metadata={"backend": self.backend_name},
                )
            )
        return results

    def count(self) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM chunks;")
                return int(cur.fetchone()[0])

    def delete_all(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE chunks, documents RESTART IDENTITY CASCADE;")
            conn.commit()


def create_vector_store(settings: Settings) -> VectorStore:
    """Instantiate the configured VectorStore backend."""
    if settings.vector_store_backend == "pgvector":
        return PgVectorStore(
            database_url=settings.database_url,
            embedding_dim=settings.pg_embedding_dim,
        )
    if settings.vector_store_backend == "local":
        return LocalNumpyVectorStore(
            index_path=settings.vector_index_path,
            meta_path=settings.vector_meta_path,
        )
    raise ValueError(f"Unsupported vector store backend: {settings.vector_store_backend!r}")
