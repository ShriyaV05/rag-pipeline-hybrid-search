"""Configurable LLM provider abstraction for grounded RAG generation.

Supported providers:
  - ollama      : Free local LLM via Ollama HTTP API (/api/chat).
  - openai      : Any OpenAI-compatible /chat/completions endpoint (OpenAI, Groq, vLLM, LM Studio).
  - extractive  : Offline deterministic sentence-extractive baseline (no LLM weights required).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

import requests

from src.config import Settings
from src.logger import get_logger
from src.models import RetrievalResult

logger = get_logger("llm")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*", re.IGNORECASE)
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "can", "do", "does", "for",
        "from", "how", "i", "in", "is", "it", "many", "much", "of", "on", "or",
        "the", "this", "to", "what", "when", "where", "which", "who", "with",
    }
)


class LLMProvider(ABC):
    """Abstract interface for answer generation providers."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        contexts: list[RetrievalResult] | None = None,
        query: str | None = None,
    ) -> str:
        """Generate an answer grounded strictly in the provided context."""


class OllamaLLMProvider(LLMProvider):
    """Local LLM generation through Ollama's /api/chat endpoint."""

    def __init__(
        self,
        model_name: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout_seconds: int = 60,
    ) -> None:
        self.provider_name = "ollama"
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        contexts: list[RetrievalResult] | None = None,
        query: str | None = None,
    ) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "stream": False,
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            response = requests.post(url, json=payload, timeout=self.timeout_seconds)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Failed to call Ollama chat endpoint at {url}. "
                f"Ensure Ollama is running and model '{self.model_name}' is pulled."
            ) from exc

        message = data.get("message") or {}
        content = message.get("content", "").strip()
        if not content:
            raise ValueError(f"Ollama returned an empty response: {data}")
        return content


class OpenAICompatibleLLMProvider(LLMProvider):
    """OpenAI-compatible /chat/completions provider (OpenAI, Groq, vLLM, LM Studio)."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout_seconds: int = 60,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        self.provider_name = "openai"
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        contexts: list[RetrievalResult] | None = None,
        query: str | None = None,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = requests.post(
            url, headers=headers, json=payload, timeout=self.timeout_seconds
        )
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"OpenAI-compatible API returned no choices: {data}")
        return str(choices[0]["message"]["content"]).strip()


class ExtractiveGroundedLLM(LLMProvider):
    """Deterministic offline extractive baseline with inline source citations.

    Selects the highest-overlap sentences/lines directly from retrieved chunks and
    attaches their `[marker]` citations verbatim. Because it copies directly from
    retrieved text, it cannot hallucinate external facts, though it cannot synthesize
    complex prose like a neural LLM.

    Intended strictly for offline verification, CI, and zero-API demos.
    """

    def __init__(self, max_sentences: int = 4, min_overlap_ratio: float = 0.30) -> None:
        self.provider_name = "extractive"
        self.model_name = "deterministic-extractive-baseline-v1"
        self.max_sentences = max_sentences
        self.min_overlap_ratio = min_overlap_ratio

    def _tokens(self, text: str) -> set[str]:
        return {t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS}

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        contexts: list[RetrievalResult] | None = None,
        query: str | None = None,
    ) -> str:
        if not contexts:
            return "I could not find sufficient information in the provided documents to answer this question."

        q_tokens = self._tokens(query or user_prompt)
        if not q_tokens:
            return "I could not find sufficient information in the provided documents to answer this question."

        # Strip generic company-name tokens when checking refusal so matching only
        # "Nexora Technologies" does not cause a false-positive non-refusal.
        salient_q_tokens = {t for t in q_tokens if t not in {"nexora", "technologies"}} or q_tokens
        min_matched_tokens = 2 if len(salient_q_tokens) >= 3 else 1

        scored_lines: list[tuple[float, int, str]] = []
        seen_text: set[str] = set()

        for marker, res in enumerate(contexts, start=1):
            title_tokens = self._tokens(res.chunk.section_title)
            for raw_line in SENTENCE_SPLIT_RE.split(res.chunk.text):
                line = raw_line.strip().lstrip("-* ").strip()
                # Skip Markdown headings, table separators, and tiny noise fragments.
                if (
                    len(line) < 15
                    or line.startswith("#")
                    or line.startswith("```")
                    or re.fullmatch(r"[\|\-\s:]+", line)
                ):
                    continue
                if line in seen_text:
                    continue

                l_tokens = self._tokens(line)
                if not l_tokens:
                    continue
                line_hits = len(salient_q_tokens & l_tokens)
                # Use line + section_title for eligibility so short bullets under a matching
                # heading (e.g. "22 paid working days" under "Annual Leave") are still found.
                combined_hits = len(salient_q_tokens & (l_tokens | title_tokens))
                overlap = combined_hits / len(salient_q_tokens)
                line_overlap = line_hits / len(salient_q_tokens)
                # Slight bonus for lines containing exact numeric values/limits and top-ranked chunks.
                has_number = 0.05 if re.search(r"\d", line) else 0.0
                rank_bonus = 0.05 / marker
                score = (0.75 * line_overlap) + (0.25 * overlap) + has_number + rank_bonus
                if (
                    line_hits >= 1
                    and combined_hits >= min_matched_tokens
                    and overlap >= self.min_overlap_ratio
                ):
                    seen_text.add(line)
                    scored_lines.append((score, marker, line))

        if not scored_lines:
            return "I could not find sufficient information in the provided documents to answer this question."

        scored_lines.sort(key=lambda item: (-item[0], item[1]))
        chosen = scored_lines[: self.max_sentences]
        formatted = [f"{line} [{marker}]" for _, marker, line in chosen]
        return " ".join(formatted)


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLMProvider from Settings."""
    provider = settings.llm_provider
    if provider == "ollama":
        return OllamaLLMProvider(
            model_name=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if provider == "openai":
        return OpenAICompatibleLLMProvider(
            model_name=settings.llm_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if provider == "extractive":
        return ExtractiveGroundedLLM()
    raise ValueError(f"Unsupported LLM provider: {provider!r}")
