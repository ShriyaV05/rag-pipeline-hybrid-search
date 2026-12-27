"""Grounded answer generation with numbered inline citations and verification."""

from __future__ import annotations

import re

from src.llm import LLMProvider
from src.models import Citation, GenerationResult, RetrievalResult

CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = """You are a precise enterprise knowledge assistant for Nexora Technologies.
Answer the user's question using ONLY the numbered context passages provided below.

Strict grounding rules:
1. Cite every factual claim using inline markers matching the passage number, e.g. [1] or [2].
2. Copy numbers, dollar amounts, percentages, SLAs, error codes, and identifiers accurately.
3. If the provided passages do not contain enough information to answer, reply exactly:
   "I could not find sufficient information in the provided documents to answer this question."
4. Never invent citation numbers or rely on outside knowledge.
5. Keep the answer concise, clear, and well-structured.
"""

INSUFFICIENT_CONTEXT_ANSWER = (
    "I could not find sufficient information in the provided documents to answer this question."
)


def build_citations(contexts: list[RetrievalResult]) -> list[Citation]:
    """Create 1-indexed Citation entries aligned with numbered context blocks."""
    citations: list[Citation] = []
    for marker, res in enumerate(contexts, start=1):
        citations.append(
            Citation(
                marker=marker,
                chunk_id=res.chunk.chunk_id,
                source_file=res.chunk.source_file,
                page_number=res.chunk.page_number,
                section_title=res.chunk.section_title,
            )
        )
    return citations


def build_user_prompt(query: str, contexts: list[RetrievalResult]) -> str:
    """Format retrieved chunks into clearly delimited numbered context passages."""
    blocks: list[str] = []
    for marker, res in enumerate(contexts, start=1):
        page_info = f", page {res.chunk.page_number}" if res.chunk.page_number is not None else ""
        header = (
            f"[{marker}] Source: {res.chunk.source_file}{page_info} | "
            f"Section: {res.chunk.section_title} | Chunk: {res.chunk.chunk_id}"
        )
        blocks.append(f"{header}\n{res.chunk.text}")

    joined_context = "\n\n---\n\n".join(blocks)
    return f"Context passages:\n\n{joined_context}\n\nQuestion: {query}\nAnswer (with inline [n] citations):"


def validate_citations(
    answer: str,
    num_contexts: int,
) -> tuple[list[int], list[int]]:
    """Return sorted unique (valid_markers, invalid_markers) found in the answer text."""
    found = sorted({int(m) for m in CITATION_MARKER_RE.findall(answer)})
    valid = [m for m in found if 1 <= m <= num_contexts]
    invalid = [m for m in found if m < 1 or m > num_contexts]
    return valid, invalid


class GroundedGenerator:
    """Wraps an LLMProvider with grounded prompting and citation validation."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def generate(
        self,
        query: str,
        contexts: list[RetrievalResult],
        retrieval_mode: str = "hybrid_rerank",
    ) -> GenerationResult:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not contexts:
            return GenerationResult(
                query=query,
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                citations=[],
                valid_citation_markers=[],
                invalid_citation_markers=[],
                provider=self.llm.provider_name,
                model=self.llm.model_name,
                retrieval_mode=retrieval_mode,
                grounded=True,
                contexts=[],
            )

        citations = build_citations(contexts)
        user_prompt = build_user_prompt(query, contexts)
        answer = self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            contexts=contexts,
            query=query,
        )
        valid_markers, invalid_markers = validate_citations(answer, len(contexts))
        is_refusal = INSUFFICIENT_CONTEXT_ANSWER.lower() in answer.lower()
        # Answer is considered grounded if it has no invalid citations and either cites
        # valid sources or explicitly refuses due to missing context.
        grounded = (len(invalid_markers) == 0) and (bool(valid_markers) or is_refusal)

        return GenerationResult(
            query=query,
            answer=answer,
            citations=citations,
            valid_citation_markers=valid_markers,
            invalid_citation_markers=invalid_markers,
            provider=self.llm.provider_name,
            model=self.llm.model_name,
            retrieval_mode=retrieval_mode,
            grounded=grounded,
            contexts=contexts,
        )
