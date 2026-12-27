"""Structure-aware multi-format document ingestion pipeline.

Preserves and extends the Phase 1 Markdown pipeline to support:
  - Markdown (.md)
  - HTML (.html, .htm)
  - Word (.docx)
  - PDF (.pdf)

Splits parsed sections cleanly along block, line, sentence, and word boundaries
with optional overlap, attaches provenance metadata, and exports chunks.jsonl.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from src.logger import get_logger
from src.models import Chunk, DocumentSection
from src.parsers import (
    FENCE_RE,
    HEADING_RE,
    SUPPORTED_EXTENSIONS,
    parse_document,
    parse_markdown_text,
    read_utf8_text,
    update_fence_state,
)

# Default chunk sizing in characters (roughly ~200-250 English tokens).
DEFAULT_MAX_CHARS = 1000
DEFAULT_OVERLAP_CHARS = 150

# Splits prose on whitespace immediately following sentence-ending punctuation.
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

logger = get_logger("ingest")

# Re-export helpers for backward compatibility with Phase 1 callers/tests.
_update_fence_state = update_fence_state
extract_text = read_utf8_text


def discover_documents(data_dir: Path) -> list[Path]:
    """Return sorted paths for all supported documents in data_dir."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Data path is not a directory: {data_dir}")

    documents: list[Path] = []
    for entry in sorted(data_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file():
            continue
        if entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            documents.append(entry)
        elif not entry.name.startswith("."):
            logger.warning("Skipping unsupported file: %s", entry.name)
    return documents


def parse_markdown_sections(text: str) -> list[dict[str, str]]:
    """Backward-compatible wrapper returning Markdown sections as plain dicts."""
    return [
        {"section_title": s.section_title, "content": s.content}
        for s in parse_markdown_text(text)
    ]


def split_into_blocks(section_text: str) -> list[str]:
    """Split section text into blank-line-separated blocks, keeping code fences intact."""
    blocks: list[str] = []
    current_lines: list[str] = []
    active_fence: tuple[str, int] | None = None

    for line in section_text.split("\n"):
        if active_fence is not None:
            current_lines.append(line)
            active_fence = update_fence_state(line, active_fence)
            continue

        if FENCE_RE.match(line):
            current_lines.append(line)
            active_fence = update_fence_state(line, active_fence)
            continue

        if line.strip() == "":
            if current_lines:
                blocks.append("\n".join(current_lines).strip())
                current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        blocks.append("\n".join(current_lines).strip())

    return [block for block in blocks if block]


def _hard_split_by_words(text: str, max_chars: int) -> list[str]:
    """Split a single long sentence/line on word boundaries, slicing unbroken tokens if needed."""
    pieces: list[str] = []
    current = ""

    for word in text.split():
        if len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(word), max_chars):
                pieces.append(word[start : start + max_chars])
            continue

        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            pieces.append(current)
            current = word

    if current:
        pieces.append(current)

    return pieces


def split_oversized_block(block: str, max_chars: int) -> list[str]:
    """Break a single block larger than max_chars into smaller readable pieces."""
    if len(block) <= max_chars:
        return [block]

    if "\n" in block:
        raw_units = [line for line in block.split("\n") if line.strip()]
        separator = "\n"
    else:
        raw_units = [s.strip() for s in SENTENCE_SPLIT_RE.split(block) if s.strip()]
        separator = " "

    pieces: list[str] = []
    current = ""

    for unit in raw_units:
        sub_units = (
            _hard_split_by_words(unit, max_chars) if len(unit) > max_chars else [unit]
        )
        for sub in sub_units:
            candidate = f"{current}{separator}{sub}" if current else sub
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    pieces.append(current)
                current = sub

    if current:
        pieces.append(current)

    return pieces


def _extract_overlap_tail(text: str, overlap_chars: int) -> str:
    """Return a clean word-boundary tail of up to overlap_chars characters."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text

    tail = text[-overlap_chars:]
    first_space = tail.find(" ")
    if first_space != -1 and first_space < len(tail) - 1:
        tail = tail[first_space + 1 :]
    return tail.strip()


def chunk_section(
    section_text: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[str]:
    """Chunk a single section into pieces up to max_chars with optional overlap."""
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars.")

    cleaned = section_text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= max_chars:
        return [cleaned]

    units: list[str] = []
    for block in split_into_blocks(cleaned):
        units.extend(split_oversized_block(block, max_chars))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for unit in units:
        sep_len = 2 if current_parts else 0
        if current_len + sep_len + len(unit) <= max_chars:
            current_parts.append(unit)
            current_len += sep_len + len(unit)
            continue

        previous_chunk = "\n\n".join(current_parts)
        chunks.append(previous_chunk)

        overlap = _extract_overlap_tail(previous_chunk, overlap_chars)
        if overlap and len(overlap) + 2 + len(unit) <= max_chars:
            current_parts = [overlap, unit]
            current_len = len(overlap) + 2 + len(unit)
        else:
            current_parts = [unit]
            current_len = len(unit)

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def build_chunks_from_sections(
    file_path: Path,
    doc_type: str,
    sections: list[DocumentSection],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[Chunk]:
    """Chunk extracted DocumentSections and attach provenance metadata."""
    chunks: list[Chunk] = []
    chunk_index = 0

    for section in sections:
        section_chunks = chunk_section(
            section.content,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        for part_idx, chunk_text in enumerate(section_chunks):
            chunks.append(
                Chunk(
                    chunk_id=f"{file_path.stem}_{chunk_index:04d}",
                    source_file=file_path.name,
                    page_number=section.page_number,
                    section_title=section.section_title,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    doc_type=doc_type,
                    metadata={
                        "char_count": len(chunk_text),
                        "section_part": part_idx + 1,
                        "section_total_parts": len(section_chunks),
                    },
                )
            )
            chunk_index += 1

    return chunks


def build_chunks_for_document(
    file_path: Path,
    text: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[dict]:
    """Process one supported document file into serialized chunk dictionaries.

    If `text` is explicitly provided, it is parsed as Markdown (preserving the
    Phase 1 helper signature).
    """
    if text is not None:
        doc_type = "markdown"
        sections = parse_markdown_text(text)
    else:
        doc_type, sections = parse_document(file_path)

    chunks = build_chunks_from_sections(
        file_path=file_path,
        doc_type=doc_type,
        sections=sections,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    return [chunk.to_dict() for chunk in chunks]


def export_chunks_jsonl(chunks: list[dict] | list[Chunk], output_path: Path) -> None:
    """Write chunks to a UTF-8 JSONL file (one JSON object per line)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            row = chunk.to_dict() if isinstance(chunk, Chunk) else chunk
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_chunks_jsonl(chunks_path: Path) -> list[Chunk]:
    """Load Chunk objects from a JSONL file created by export_chunks_jsonl."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    chunks: list[Chunk] = []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                chunks.append(Chunk.from_dict(json.loads(stripped)))
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(
                    f"Malformed chunk at {chunks_path}:{lineno}: {exc}"
                ) from exc
    return chunks


def ingest_directory(
    data_dir: Path,
    output_path: Path,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> tuple[int, list[dict]]:
    """Run the multi-format ingestion pipeline over all supported files in data_dir."""
    documents = discover_documents(data_dir)
    all_chunks: list[dict] = []

    for doc_path in documents:
        try:
            doc_chunks = build_chunks_for_document(
                doc_path,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        except Exception as exc:
            logger.error("Failed to ingest %s: %s", doc_path.name, exc)
            raise

        if not doc_chunks:
            logger.warning("No extractable body content in %s (0 chunks).", doc_path.name)
        else:
            logger.info("Ingested %s -> %d chunks", doc_path.name, len(doc_chunks))
        all_chunks.extend(doc_chunks)

    export_chunks_jsonl(all_chunks, output_path)
    return len(documents), all_chunks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone ingestion runs."""
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Ingest MD, HTML, DOCX, and PDF documents into structure-aware JSONL chunks."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data",
        help="Directory containing source documents (default: ./data).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "chunks.jsonl",
        help="Output JSONL file path (default: ./chunks.jsonl).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"Maximum characters per chunk (default: {DEFAULT_MAX_CHARS}).",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=DEFAULT_OVERLAP_CHARS,
        help=f"Overlap characters between split chunks (default: {DEFAULT_OVERLAP_CHARS}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    doc_count, chunks = ingest_directory(
        data_dir=args.data_dir,
        output_path=args.output,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
    )
    print(f"Processed {doc_count} document(s) -> generated {len(chunks)} chunk(s).")
    print(f"Exported to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
