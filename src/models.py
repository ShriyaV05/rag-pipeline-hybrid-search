"""Shared data models used across ingestion, retrieval, generation, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class DocumentSection:
    """Intermediate representation of a logical section extracted from a document."""

    section_title: str
    content: str
    page_number: int | None = None


@dataclass(slots=True)
class Chunk:
    """A retrievable text chunk with preserved structural and provenance metadata."""

    chunk_id: str
    source_file: str
    page_number: int | None
    section_title: str
    chunk_index: int
    text: str
    doc_type: str = "markdown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize chunk to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        """Deserialize a chunk from a dictionary (e.g. a JSONL row)."""
        return cls(
            chunk_id=str(data["chunk_id"]),
            source_file=str(data["source_file"]),
            page_number=data.get("page_number"),
            section_title=str(data["section_title"]),
            chunk_index=int(data["chunk_index"]),
            text=str(data["text"]),
            doc_type=str(data.get("doc_type", "markdown")),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(slots=True)
class RetrievalResult:
    """A chunk scored and ranked by a single or fused retrieval stage."""

    chunk: Chunk
    score: float
    rank: int
    retriever: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize result cleanly for CLI output, evaluation, and debugging."""
        return {
            "rank": self.rank,
            "score": round(self.score, 6),
            "retriever": self.retriever,
            "chunk_id": self.chunk.chunk_id,
            "source_file": self.chunk.source_file,
            "page_number": self.chunk.page_number,
            "section_title": self.chunk.section_title,
            "text": self.chunk.text,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class Citation:
    """Inline citation reference linked back to a retrieved source chunk."""

    marker: int
    chunk_id: str
    source_file: str
    page_number: int | None
    section_title: str

    def format_label(self) -> str:
        """Human-readable citation label (includes page number when present)."""
        if self.page_number is not None:
            return f"[{self.marker}] {self.source_file} (p. {self.page_number}) — {self.section_title}"
        return f"[{self.marker}] {self.source_file} — {self.section_title}"


@dataclass(slots=True)
class GenerationResult:
    """Final grounded answer with validated inline citations and source context."""

    query: str
    answer: str
    citations: list[Citation]
    valid_citation_markers: list[int]
    invalid_citation_markers: list[int]
    provider: str
    model: str
    retrieval_mode: str
    grounded: bool
    contexts: list[RetrievalResult]

    def to_dict(self) -> dict[str, Any]:
        """Serialize generation output cleanly for inspection and evaluation."""
        return {
            "query": self.query,
            "answer": self.answer,
            "provider": self.provider,
            "model": self.model,
            "retrieval_mode": self.retrieval_mode,
            "grounded": self.grounded,
            "valid_citation_markers": self.valid_citation_markers,
            "invalid_citation_markers": self.invalid_citation_markers,
            "citations": [
                {
                    "marker": c.marker,
                    "chunk_id": c.chunk_id,
                    "source_file": c.source_file,
                    "page_number": c.page_number,
                    "section_title": c.section_title,
                    "label": c.format_label(),
                }
                for c in self.citations
            ],
            "contexts": [r.to_dict() for r in self.contexts],
        }
