"""Unified CLI entry point for the Hybrid RAG Pipeline.

Subcommands:
  ingest   - Parse MD/HTML/DOCX/PDF documents from DATA_DIR into chunks.jsonl
  migrate  - Apply SQL migrations to PostgreSQL + pgvector
  index    - Embed chunks and store in vector store + build BM25 index
  query    - Retrieve and generate a grounded cited answer for a question
  compare  - Show side-by-side Dense vs BM25 vs Hybrid (RRF) vs Hybrid+Rerank results
  eval     - Run IR metrics (and optional Ragas evaluation) over eval/test_cases.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sql.migrate import apply_migrations  # noqa: E402
from src.bm25 import BM25Retriever  # noqa: E402
from src.config import Settings, load_settings  # noqa: E402
from src.embeddings import create_embedding_provider  # noqa: E402
from src.evaluate import (  # noqa: E402
    COMPARISON_MODES,
    evaluate_retrieval_and_generation,
    load_test_cases,
    run_ragas_evaluation,
    save_eval_report,
)
from src.generator import GroundedGenerator  # noqa: E402
from src.hybrid_retriever import VALID_MODES, HybridRetriever  # noqa: E402
from src.ingest import ingest_directory, load_chunks_jsonl  # noqa: E402
from src.llm import create_llm_provider  # noqa: E402
from src.logger import get_logger  # noqa: E402
from src.reranker import create_reranker  # noqa: E402
from src.vector_store import create_vector_store  # noqa: E402


def _build_runtime_components(settings: Settings):
    """Instantiate embedder, vector store, BM25 index, reranker, retriever, and generator."""
    embedder = create_embedding_provider(settings)
    vector_store = create_vector_store(settings)
    bm25 = BM25Retriever.load(settings.bm25_index_path)
    reranker = create_reranker(settings)
    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_retriever=bm25,
        reranker=reranker,
        dense_top_k=settings.dense_top_k,
        bm25_top_k=settings.bm25_top_k,
        rrf_k=settings.rrf_k,
        rerank_candidates=settings.rerank_candidates,
    )
    llm = create_llm_provider(settings)
    generator = GroundedGenerator(llm)
    return embedder, vector_store, bm25, reranker, retriever, generator


def cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    logger = get_logger("pipeline", settings.log_level)
    data_dir = args.data_dir or settings.data_dir
    output = args.output or settings.chunks_path
    doc_count, chunks = ingest_directory(
        data_dir=data_dir,
        output_path=output,
        max_chars=args.max_chars or settings.max_chars,
        overlap_chars=args.overlap_chars if args.overlap_chars is not None else settings.overlap_chars,
    )
    logger.info("Ingested %d document(s) -> %d chunk(s) saved to %s", doc_count, len(chunks), output)
    return 0


def cmd_migrate(_args: argparse.Namespace, settings: Settings) -> int:
    logger = get_logger("pipeline", settings.log_level)
    applied = apply_migrations(settings.database_url, settings.pg_embedding_dim)
    logger.info("Migrations complete. Newly applied: %s", applied or "none (up to date)")
    return 0


def cmd_index(args: argparse.Namespace, settings: Settings) -> int:
    logger = get_logger("pipeline", settings.log_level)
    chunks_path = args.chunks or settings.chunks_path
    chunks = load_chunks_jsonl(chunks_path)
    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}. Run `ingest` first.")

    embedder = create_embedding_provider(settings)
    logger.info(
        "Embedding %d chunks with provider=%s model=%s (dim=%d)...",
        len(chunks),
        embedder.provider_name,
        embedder.model_name,
        embedder.dimension,
    )
    texts = [f"{c.section_title}\n{c.text}" for c in chunks]
    vectors = embedder.embed_texts(texts)

    vector_store = create_vector_store(settings)
    if args.reset:
        vector_store.delete_all()
    upserted = vector_store.upsert(chunks, vectors)
    logger.info(
        "Stored %d vector(s) in backend=%s (total=%d).",
        upserted,
        vector_store.backend_name,
        vector_store.count(),
    )

    bm25 = BM25Retriever(k1=settings.bm25_k1, b=settings.bm25_b)
    bm25.index(chunks)
    bm25.save(settings.bm25_index_path)
    logger.info("Saved BM25 index (%d chunks) to %s", bm25.count(), settings.bm25_index_path)
    return 0


def cmd_query(args: argparse.Namespace, settings: Settings) -> int:
    embedder, vector_store, _bm25, reranker, retriever, generator = _build_runtime_components(settings)
    filters = {"source_file": args.source_file} if args.source_file else None
    results = retriever.retrieve(
        query=args.question,
        mode=args.mode,
        top_k=args.top_k or settings.final_top_k,
        filters=filters,
    )
    gen = generator.generate(args.question, results, retrieval_mode=args.mode)

    if args.json:
        output = gen.to_dict()
        output["backends"] = {
            "embedding": f"{embedder.provider_name}:{embedder.model_name}",
            "vector_store": vector_store.backend_name,
            "reranker": f"{reranker.provider_name}:{reranker.model_name}",
            "llm": f"{generator.llm.provider_name}:{generator.llm.model_name}",
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    print(f"Question : {gen.query}")
    print(f"Mode     : {gen.retrieval_mode}")
    print(
        f"Backends : embed={embedder.provider_name} | store={vector_store.backend_name} "
        f"| rerank={reranker.provider_name} | llm={generator.llm.provider_name}"
    )
    print(f"Grounded : {gen.grounded} (valid={gen.valid_citation_markers}, invalid={gen.invalid_citation_markers})")
    print("\nAnswer:")
    print(gen.answer)
    print("\nSources:")
    for cite in gen.citations:
        if cite.marker in gen.valid_citation_markers or not gen.valid_citation_markers:
            print(f"  {cite.format_label()} [{cite.chunk_id}]")
    return 0


def cmd_compare(args: argparse.Namespace, settings: Settings) -> int:
    _embedder, _store, _bm25, _reranker, retriever, _gen = _build_runtime_components(settings)
    top_k = args.top_k or settings.final_top_k
    print(f"Query: {args.question}\n")
    for mode in COMPARISON_MODES:
        results = retriever.retrieve(args.question, mode=mode, top_k=top_k)
        print(f"--- {mode.upper()} (top {top_k}) ---")
        for r in results:
            print(
                f"  #{r.rank} [{r.score:.4f}] {r.chunk.chunk_id} "
                f"({r.chunk.source_file} | {r.chunk.section_title})"
            )
        print()
    return 0


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    logger = get_logger("pipeline", settings.log_level)
    embedder, vector_store, _bm25, reranker, retriever, generator = _build_runtime_components(settings)
    test_cases = load_test_cases(args.test_cases or settings.eval_cases_path)
    top_k = args.top_k or settings.final_top_k

    report = evaluate_retrieval_and_generation(
        retriever=retriever,
        generator=generator,
        test_cases=test_cases,
        top_k=top_k,
    )
    report["backends"] = {
        "embedding": f"{embedder.provider_name}:{embedder.model_name}",
        "vector_store": vector_store.backend_name,
        "reranker": f"{reranker.provider_name}:{reranker.model_name}",
        "llm": f"{generator.llm.provider_name}:{generator.llm.model_name}",
    }

    if args.skip_ragas:
        report["ragas"] = {
            "status": "skipped",
            "reason": "Skipped via --skip-ragas flag.",
            "scores_by_mode": {},
        }
    else:
        report["ragas"] = run_ragas_evaluation(report["details_by_mode"], settings)

    out_path = save_eval_report(report, settings.eval_results_dir, args.output_name)
    logger.info("Saved evaluation report to %s", out_path)

    print("=== RETRIEVAL & GENERATION COMPARISON ===")
    print(json.dumps({"backends": report["backends"], "summary_by_mode": report["summary_by_mode"]}, indent=2))
    print("\n=== RAGAS EVALUATION ===")
    print(json.dumps(report["ragas"], indent=2))
    print(f"\nFull report written to: {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag",
        description="End-to-end RAG Pipeline with Hybrid Search (Dense + BM25 + RRF + Reranking).",
    )
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Parse and chunk documents into chunks.jsonl.")
    p_ingest.add_argument("--data-dir", type=Path, default=None)
    p_ingest.add_argument("--output", type=Path, default=None)
    p_ingest.add_argument("--max-chars", type=int, default=None)
    p_ingest.add_argument("--overlap-chars", type=int, default=None)

    sub.add_parser("migrate", help="Apply SQL migrations to PostgreSQL + pgvector.")

    p_index = sub.add_parser("index", help="Embed chunks and build vector + BM25 indexes.")
    p_index.add_argument("--chunks", type=Path, default=None)
    p_index.add_argument("--reset", action="store_true", help="Clear existing vector store first.")

    p_query = sub.add_parser("query", help="Ask a question and get a grounded cited answer.")
    p_query.add_argument("question", type=str)
    p_query.add_argument("--mode", choices=VALID_MODES, default="hybrid_rerank")
    p_query.add_argument("--top-k", type=int, default=None)
    p_query.add_argument("--source-file", type=str, default=None)
    p_query.add_argument("--json", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare Dense, BM25, Hybrid, and Hybrid+Rerank side-by-side.")
    p_cmp.add_argument("question", type=str)
    p_cmp.add_argument("--top-k", type=int, default=None)

    p_eval = sub.add_parser("eval", help="Evaluate retrieval & generation across all modes.")
    p_eval.add_argument("--test-cases", type=Path, default=None)
    p_eval.add_argument("--top-k", type=int, default=None)
    p_eval.add_argument("--skip-ragas", action="store_true")
    p_eval.add_argument("--output-name", type=str, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings(args.env_file)

    dispatch = {
        "ingest": cmd_ingest,
        "migrate": cmd_migrate,
        "index": cmd_index,
        "query": cmd_query,
        "compare": cmd_compare,
        "eval": cmd_eval,
    }
    return dispatch[args.command](args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
