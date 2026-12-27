"""Unit tests for grounded generation and inline citation validation."""

from src.generator import (
    GroundedGenerator,
    INSUFFICIENT_CONTEXT_ANSWER,
    validate_citations,
)
from src.llm import ExtractiveGroundedLLM, LLMProvider
from src.models import Chunk, RetrievalResult


class _FakeHallucinatingCitationLLM(LLMProvider):
    provider_name = "fake"
    model_name = "fake-bad-cite"

    def generate(self, system_prompt, user_prompt, contexts=None, query=None):
        return "Employees get 22 days [1] and free yachts [9]."


def _contexts() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            chunk=Chunk(
                "hr_0004",
                "hr_policy.md",
                None,
                "2.1 Annual Leave",
                4,
                "Allowance: 22 paid working days per calendar year, accrued at 1.83 days per month. Carryover limit: up to 5 unused days.",
            ),
            score=0.9,
            rank=1,
            retriever="rerank",
        )
    ]


def test_validate_citations():
    valid, invalid = validate_citations("Fact A [1] and Fact B [3] and bad [7].", num_contexts=3)
    assert valid == [1, 3]
    assert invalid == [7]


def test_extractive_grounded_generator_cites_sources():
    gen = GroundedGenerator(ExtractiveGroundedLLM())
    result = gen.generate("How many annual leave days do employees get?", _contexts())
    assert result.grounded is True
    assert result.valid_citation_markers == [1]
    assert result.invalid_citation_markers == []
    assert "22" in result.answer


def test_generator_flags_invalid_citation():
    gen = GroundedGenerator(_FakeHallucinatingCitationLLM())
    result = gen.generate("Annual leave?", _contexts())
    assert result.grounded is False
    assert result.invalid_citation_markers == [9]


def test_generator_refuses_when_no_context():
    gen = GroundedGenerator(ExtractiveGroundedLLM())
    result = gen.generate("What is the stock price?", [])
    assert result.grounded is True
    assert result.answer == INSUFFICIENT_CONTEXT_ANSWER
