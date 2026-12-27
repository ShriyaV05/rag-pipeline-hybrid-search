"""End-to-end integration test running the full offline RAG pipeline."""

from pathlib import Path

from src.bm25 import BM25Retriever
from src.embeddings import LocalHashEmbeddingProvider
from src.evaluate import evaluate_retrieval_and_generation, load_test_cases
from src.generator import GroundedGenerator
from src.hybrid_retriever import HybridRetriever
from src.ingest import ingest_directory, load_chunks_jsonl
from src.llm import ExtractiveGroundedLLM
from src.reranker import TokenOverlapReranker
from src.vector_store import LocalNumpyVectorStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_full_end_to_end_pipeline(tmp_path: Path):
    chunks_path = tmp_path / "chunks.jsonl"
    doc_count, raw_chunks = ingest_directory(PROJECT_ROOT / "data", chunks_path)
    assert doc_count == 8  # 5 MD + 1 HTML + 1 DOCX + 1 PDF
    assert len(raw_chunks) >= 60

    chunks = load_chunks_jsonl(chunks_path)
    embedder = LocalHashEmbeddingProvider(dimension=384)
    vectors = embedder.embed_texts([f"{c.section_title}\n{c.text}" for c in chunks])

    store = LocalNumpyVectorStore(tmp_path / "vec.npz", tmp_path / "meta.json")
    assert store.upsert(chunks, vectors) == len(chunks)

    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.index(chunks)
    bm25.save(tmp_path / "bm25.json")
    bm25_loaded = BM25Retriever.load(tmp_path / "bm25.json")

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=store,
        bm25_retriever=bm25_loaded,
        reranker=TokenOverlapReranker(),
    )
    generator = GroundedGenerator(ExtractiveGroundedLLM())

    # Cross-format spot checks
    ans_pdf = generator.generate(
        "What is the RTO for Tier 0 services in the incident playbook?",
        retriever.retrieve("RTO for Tier 0 services incident playbook", mode="hybrid_rerank", top_k=3),
    )
    assert ans_pdf.grounded
    assert "30 minutes" in ans_pdf.answer
    assert any(c.source_file == "incident_playbook.pdf" and c.page_number == 1 for c in ans_pdf.citations)

    # Full eval suite across all 4 modes
    cases = load_test_cases(PROJECT_ROOT / "eval" / "test_cases.json")
    report = evaluate_retrieval_and_generation(retriever, generator, cases, top_k=5)
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        summary = report["summary_by_mode"][mode]
        assert summary["invalid_citation_cases"] == 0
        assert summary["hit_at_5"] >= 0.80
        neg_case = next(r for r in report["details_by_mode"][mode] if r["unanswerable"])
        assert "could not find sufficient information" in neg_case["answer"].lower()
