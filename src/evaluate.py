"""Evaluation suite: exact IR retrieval metrics + optional Ragas LLM-as-judge evaluation.

Always compares retrieval strategies side-by-side on the exact same reproducible test cases:
  - dense          : Dense vector search only
  - bm25           : Okapi BM25 lexical search only
  - hybrid         : Dense + BM25 fused via Reciprocal Rank Fusion (RRF)
  - hybrid_rerank  : Hybrid (RRF) followed by reranking

Ragas integration runs ONLY when `ragas` is installed and an LLM judge endpoint
(Ollama or OpenAI-compatible) is configured and reachable. Otherwise it reports
`status: "skipped"` explicitly with zero fabricated metrics.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import Settings
from src.generator import GroundedGenerator
from src.hybrid_retriever import HybridRetriever
from src.logger import get_logger
from src.models import RetrievalResult

logger = get_logger("evaluate")

COMPARISON_MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


def load_test_cases(path: Path) -> list[dict[str, Any]]:
    """Load golden evaluation Q&A cases from JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Evaluation test cases file not found: {path}")
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Test cases file must contain a non-empty JSON list: {path}")
    return cases


def compute_ir_metrics_for_case(
    results: list[RetrievalResult],
    expected_sources: list[str],
    expected_keywords: list[str] | None = None,
    k: int = 5,
) -> dict[str, float]:
    """Compute Hit@K, Recall@K, MRR, NDCG@K, and KeywordRecall@K for one query."""
    top = results[:k]
    expected_set = {s.lower() for s in expected_sources}
    if not expected_set:
        return {"hit_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0, "keyword_recall": 0.0}

    # Deduplicate source files in ranked order so repeated chunks from the same file
    # do not inflate Recall@K or NDCG@K.
    seen_relevant: set[str] = set()
    first_rel_rank: int | None = None
    dcg = 0.0

    for rank, item in enumerate(top, start=1):
        src = item.chunk.source_file.lower()
        if src in expected_set and src not in seen_relevant:
            seen_relevant.add(src)
            if first_rel_rank is None:
                first_rel_rank = rank
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(expected_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    hit_at_k = 1.0 if seen_relevant else 0.0
    recall_at_k = len(seen_relevant) / len(expected_set)
    mrr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0
    ndcg_at_k = (dcg / idcg) if idcg > 0.0 else 0.0

    if expected_keywords:
        combined_text = " ".join(f"{r.chunk.section_title} {r.chunk.text}" for r in top).lower()
        matched_kw = sum(1 for kw in expected_keywords if kw.lower() in combined_text)
        keyword_recall = matched_kw / len(expected_keywords)
    else:
        keyword_recall = 1.0

    return {
        "hit_at_k": hit_at_k,
        "recall_at_k": recall_at_k,
        "mrr": mrr,
        "ndcg_at_k": ndcg_at_k,
        "keyword_recall": keyword_recall,
    }


def evaluate_retrieval_and_generation(
    retriever: HybridRetriever,
    generator: GroundedGenerator,
    test_cases: list[dict[str, Any]],
    top_k: int = 5,
    modes: tuple[str, ...] = COMPARISON_MODES,
) -> dict[str, Any]:
    """Run real IR + citation evaluation across multiple retrieval modes."""
    summary_by_mode: dict[str, dict[str, Any]] = {}
    per_case_outputs: dict[str, list[dict[str, Any]]] = {}

    for mode in modes:
        case_metrics: list[dict[str, float]] = []
        mode_records: list[dict[str, Any]] = []
        latencies_ms: list[float] = []
        grounded_count = 0
        invalid_cite_count = 0
        answer_kw_recalls: list[float] = []

        for case in test_cases:
            query = case["question"]
            expected_sources = case.get("expected_sources", [])
            expected_keywords = case.get("expected_keywords", [])
            is_unanswerable = bool(case.get("unanswerable", False))

            t0 = time.perf_counter()
            results = retriever.retrieve(query, mode=mode, top_k=top_k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            gen = generator.generate(query, results, retrieval_mode=mode)
            if gen.grounded:
                grounded_count += 1
            if gen.invalid_citation_markers:
                invalid_cite_count += 1

            metrics = (
                compute_ir_metrics_for_case(results, expected_sources, expected_keywords, k=top_k)
                if not is_unanswerable
                else {
                    "hit_at_k": 1.0,
                    "recall_at_k": 1.0,
                    "mrr": 1.0,
                    "ndcg_at_k": 1.0,
                    "keyword_recall": 1.0,
                }
            )
            if not is_unanswerable:
                case_metrics.append(metrics)
                if expected_keywords:
                    ans_lower = gen.answer.lower()
                    ans_kw = sum(1 for kw in expected_keywords if kw.lower() in ans_lower) / len(
                        expected_keywords
                    )
                    answer_kw_recalls.append(ans_kw)

            mode_records.append(
                {
                    "id": case.get("id"),
                    "category": case.get("category", "general"),
                    "question": query,
                    "unanswerable": is_unanswerable,
                    "expected_sources": expected_sources,
                    "retrieved_sources": [r.chunk.source_file for r in results],
                    "retrieved_chunk_ids": [r.chunk.chunk_id for r in results],
                    "retrieved_contexts": [r.chunk.text for r in results],
                    "reference": case.get("ground_truth", ""),
                    "answer": gen.answer,
                    "valid_citations": gen.valid_citation_markers,
                    "invalid_citations": gen.invalid_citation_markers,
                    "grounded": gen.grounded,
                    "latency_ms": round(elapsed_ms, 2),
                    "metrics": {k: round(v, 4) for k, v in metrics.items()},
                }
            )

        n_answerable = len(case_metrics) or 1
        n_total = len(test_cases) or 1
        avg = lambda key: round(sum(m[key] for m in case_metrics) / n_answerable, 4)

        summary_by_mode[mode] = {
            "num_cases": len(test_cases),
            "num_answerable": len(case_metrics),
            f"hit_at_{top_k}": avg("hit_at_k"),
            f"recall_at_{top_k}": avg("recall_at_k"),
            "mrr": avg("mrr"),
            f"ndcg_at_{top_k}": avg("ndcg_at_k"),
            f"context_keyword_recall_at_{top_k}": avg("keyword_recall"),
            "answer_keyword_recall": round(
                sum(answer_kw_recalls) / len(answer_kw_recalls), 4
            )
            if answer_kw_recalls
            else None,
            "grounded_rate": round(grounded_count / n_total, 4),
            "invalid_citation_cases": invalid_cite_count,
            "avg_retrieval_latency_ms": round(sum(latencies_ms) / n_total, 2),
        }
        per_case_outputs[mode] = mode_records

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "summary_by_mode": summary_by_mode,
        "details_by_mode": per_case_outputs,
    }


def run_ragas_evaluation(
    per_case_outputs: dict[str, list[dict[str, Any]]],
    settings: Settings,
    modes: tuple[str, ...] = ("dense", "hybrid", "hybrid_rerank"),
) -> dict[str, Any]:
    """Run Ragas evaluation if dependencies and an LLM judge are available.

    Returns an honest status report:
      - {"status": "completed", "scores_by_mode": {...}} when Ragas actually executed.
      - {"status": "skipped", "reason": "..."} when prerequisites are missing.
    """
    try:
        import ragas  # noqa: F401
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        return {
            "status": "skipped",
            "reason": (
                f"Optional Ragas dependencies are not installed ({exc}). "
                "Install with: pip install ragas datasets langchain-openai (or langchain-ollama)."
            ),
            "scores_by_mode": {},
        }

    # Build judge LLM / embeddings according to configured environment.
    try:
        if settings.openai_api_key:
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings

            judge_llm = ChatOpenAI(
                model=settings.ragas_llm_model or settings.llm_model,
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                temperature=0.0,
            )
            judge_embeddings = OpenAIEmbeddings(
                model=settings.ragas_embedding_model or "text-embedding-3-small",
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
            )
            judge_label = f"openai-compatible:{settings.ragas_llm_model or settings.llm_model}"
        elif settings.llm_provider == "ollama":
            import requests

            # Quick reachability check so we fail cleanly instead of hanging.
            requests.get(f"{settings.ollama_base_url}/api/tags", timeout=3).raise_for_status()
            from langchain_ollama import ChatOllama, OllamaEmbeddings

            judge_llm = ChatOllama(
                model=settings.ragas_llm_model or settings.llm_model,
                base_url=settings.ollama_base_url,
                temperature=0.0,
            )
            judge_embeddings = OllamaEmbeddings(
                model=settings.ragas_embedding_model or "nomic-embed-text",
                base_url=settings.ollama_base_url,
            )
            judge_label = f"ollama:{settings.ragas_llm_model or settings.llm_model}"
        else:
            return {
                "status": "skipped",
                "reason": (
                    "Ragas requires an LLM judge (configure Ollama at OLLAMA_BASE_URL or "
                    "set OPENAI_API_KEY). Extractive baseline cannot serve as a Ragas judge."
                ),
                "scores_by_mode": {},
            }
    except Exception as exc:
        return {
            "status": "skipped",
            "reason": f"Ragas judge LLM/embeddings not reachable or missing wrapper package: {exc}",
            "scores_by_mode": {},
        }

    scores_by_mode: dict[str, dict[str, float]] = {}
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    for mode in modes:
        records = [r for r in per_case_outputs.get(mode, []) if not r.get("unanswerable")]
        if not records:
            continue
        dataset = Dataset.from_dict(
            {
                "question": [r["question"] for r in records],
                "answer": [r["answer"] for r in records],
                "contexts": [r["retrieved_contexts"] for r in records],
                "ground_truth": [r["reference"] for r in records],
            }
        )
        logger.info("Running Ragas evaluation for mode=%s (%d samples)...", mode, len(records))
        result = ragas_evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=judge_llm,
            embeddings=judge_embeddings,
        )
        df = result.to_pandas()
        mode_scores: dict[str, float] = {}
        for col in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
            if col in df.columns:
                valid_vals = df[col].dropna()
                if len(valid_vals) > 0:
                    mode_scores[col] = round(float(valid_vals.mean()), 4)
        scores_by_mode[mode] = mode_scores

    return {
        "status": "completed",
        "judge": judge_label,
        "scores_by_mode": scores_by_mode,
    }


def save_eval_report(report: dict[str, Any], results_dir: Path, filename: str | None = None) -> Path:
    """Save full evaluation JSON report to eval/results/."""
    results_dir.mkdir(parents=True, exist_ok=True)
    name = filename or "latest_eval_report.json"
    out_path = results_dir / name
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
