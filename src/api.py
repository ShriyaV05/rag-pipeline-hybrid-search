"""FastAPI web backend exposing the existing Hybrid RAG pipeline.

Reuses all existing pipeline modules (`src.ingest`, `src.embeddings`,
`src.vector_store`, `src.bm25`, `src.reranker`, `src.hybrid_retriever`,
`src.llm`, `src.generator`, `src.evaluate`) without rewriting any RAG logic.
"""

from __future__ import annotations

import re
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.bm25 import BM25Retriever
from src.config import PROJECT_ROOT, Settings, load_settings
from src.embeddings import create_embedding_provider
from src.evaluate import (
    COMPARISON_MODES,
    evaluate_retrieval_and_generation,
    load_test_cases,
    run_ragas_evaluation,
    save_eval_report,
)
from src.generator import GroundedGenerator
from src.hybrid_retriever import VALID_MODES, HybridRetriever
from src.ingest import discover_documents, ingest_directory, load_chunks_jsonl
from src.llm import create_llm_provider
from src.logger import get_logger
from src.parsers import EXTENSION_TO_DOC_TYPE, SUPPORTED_EXTENSIONS
from src.reranker import create_reranker
from src.vector_store import create_vector_store

WEB_DIR = PROJECT_ROOT / "web"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per file safety limit
SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")

logger = get_logger("api")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    mode: str = Field(default="hybrid_rerank")
    top_k: int = Field(default=5, ge=1, le=20)
    source_file: str | None = Field(default=None)


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)


class EvalRunRequest(BaseModel):
    top_k: int = Field(default=5, ge=1, le=10)
    run_ragas: bool = Field(default=False)


def _sanitize_filename(raw_name: str) -> str:
    """Prevent path traversal and strip unsafe characters from uploaded filenames."""
    base = Path(raw_name).name.strip()
    if not base:
        raise ValueError("Uploaded file must have a valid filename.")
    stem = SAFE_FILENAME_RE.sub("_", Path(base).stem).strip("._-") or "document"
    suffix = Path(base).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type {suffix!r}. Allowed types: {allowed}.")
    return f"{stem}{suffix}"


class RAGServiceState:
    """Thread-safe container holding runtime settings, pipeline state, and cached components."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings: Settings = settings or load_settings()
        self.lock = threading.RLock()
        self.ingestion_status: str = "idle"
        self.last_ingested_at: str | None = None
        self.last_indexed_at: str | None = None
        self.last_error: str | None = None

        self.embedder = None
        self.vector_store = None
        self.bm25: BM25Retriever | None = None
        self.reranker = None
        self.retriever: HybridRetriever | None = None
        self.generator: GroundedGenerator | None = None
        self._components_error: str | None = None

        self.try_load_components()

    def try_load_components(self) -> None:
        """Attempt to load runtime retriever & generator without crashing app startup."""
        with self.lock:
            self._components_error = None
            try:
                embedder = create_embedding_provider(self.settings)
                vector_store = create_vector_store(self.settings)
                reranker = create_reranker(self.settings)
                llm = create_llm_provider(self.settings)

                self.embedder = embedder
                self.vector_store = vector_store
                self.reranker = reranker
                self.generator = GroundedGenerator(llm)

                if self.settings.bm25_index_path.exists():
                    self.bm25 = BM25Retriever.load(self.settings.bm25_index_path)
                    self.retriever = HybridRetriever(
                        embedder=embedder,
                        vector_store=vector_store,
                        bm25_retriever=self.bm25,
                        reranker=reranker,
                        dense_top_k=self.settings.dense_top_k,
                        bm25_top_k=self.settings.bm25_top_k,
                        rrf_k=self.settings.rrf_k,
                        rerank_candidates=self.settings.rerank_candidates,
                    )
                else:
                    self.bm25 = None
                    self.retriever = None
            except Exception as exc:
                self._components_error = str(exc)
                logger.warning("Runtime components not fully initialized: %s", exc)

    def ensure_ready(self) -> tuple[HybridRetriever, GroundedGenerator]:
        """Return active retriever and generator, raising HTTP 409 if not yet indexed."""
        with self.lock:
            if self._components_error:
                raise HTTPException(
                    status_code=503,
                    detail=f"Backend configuration error: {self._components_error}",
                )
            if self.retriever is None or self.generator is None or self.vector_store is None:
                raise HTTPException(
                    status_code=409,
                    detail="Indexes are not built yet. Run Ingest Documents and Build Index first.",
                )
            if self.bm25 is None or self.bm25.count() == 0:
                raise HTTPException(
                    status_code=409,
                    detail="BM25 index is empty. Run Ingest Documents and Build Index first.",
                )
            try:
                vec_count = self.vector_store.count()
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Vector store unavailable ({self.vector_store.backend_name}): {exc}",
                ) from exc
            if vec_count == 0:
                raise HTTPException(
                    status_code=409,
                    detail="Vector store is empty. Run Build Index before querying.",
                )
            return self.retriever, self.generator

    def list_documents(self) -> list[dict[str, Any]]:
        """List supported documents in data_dir along with chunk counts from chunks.jsonl."""
        chunk_counts: Counter[str] = Counter()
        if self.settings.chunks_path.exists():
            try:
                for chunk in load_chunks_jsonl(self.settings.chunks_path):
                    chunk_counts[chunk.source_file] += 1
            except Exception:
                pass

        docs: list[dict[str, Any]] = []
        if self.settings.data_dir.exists():
            for path in discover_documents(self.settings.data_dir):
                stat = path.stat()
                suffix = path.suffix.lower()
                docs.append(
                    {
                        "filename": path.name,
                        "doc_type": EXTENSION_TO_DOC_TYPE.get(suffix, suffix.lstrip(".")),
                        "size_bytes": stat.st_size,
                        "modified_at": datetime.fromtimestamp(
                            stat.st_mtime, tz=timezone.utc
                        ).isoformat(),
                        "chunk_count": chunk_counts.get(path.name, 0),
                        "ingested": chunk_counts.get(path.name, 0) > 0,
                    }
                )
        return docs

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            docs = self.list_documents()
            chunk_count = 0
            if self.settings.chunks_path.exists():
                try:
                    chunk_count = len(load_chunks_jsonl(self.settings.chunks_path))
                except Exception:
                    chunk_count = 0

            vector_count = 0
            vector_error: str | None = None
            if self.vector_store is not None:
                try:
                    vector_count = self.vector_store.count()
                except Exception as exc:
                    vector_error = str(exc)

            bm25_count = self.bm25.count() if self.bm25 is not None else 0
            ingested_docs = sum(1 for d in docs if d["ingested"])
            index_ready = (
                self._components_error is None
                and vector_error is None
                and vector_count > 0
                and bm25_count > 0
            )
            if self.ingestion_status == "idle" and index_ready:
                effective_status = "ready"
            elif self.ingestion_status == "idle" and chunk_count > 0:
                effective_status = "ingested"
            else:
                effective_status = self.ingestion_status

            latest_eval_path = self.settings.eval_results_dir / "latest_eval_report.json"
            return {
                "status": effective_status,
                "index_ready": index_ready,
                "document_count": len(docs),
                "ingested_document_count": ingested_docs,
                "chunk_count": chunk_count,
                "vector_count": vector_count,
                "bm25_count": bm25_count,
                "last_ingested_at": self.last_ingested_at,
                "last_indexed_at": self.last_indexed_at,
                "last_error": self.last_error or self._components_error or vector_error,
                "has_eval_report": latest_eval_path.exists(),
                "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
                "backends": {
                    "embedding": (
                        f"{self.embedder.provider_name}:{self.embedder.model_name}"
                        if self.embedder
                        else f"{self.settings.embedding_provider}:{self.settings.embedding_model}"
                    ),
                    "vector_store": self.settings.vector_store_backend,
                    "reranker": (
                        f"{self.reranker.provider_name}:{self.reranker.model_name}"
                        if self.reranker
                        else f"{self.settings.reranker_provider}:{self.settings.reranker_model}"
                    ),
                    "llm": (
                        f"{self.generator.llm.provider_name}:{self.generator.llm.model_name}"
                        if self.generator
                        else f"{self.settings.llm_provider}:{self.settings.llm_model}"
                    ),
                },
                "documents": docs,
            }


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory so tests can inject isolated temporary Settings."""
    app = FastAPI(
        title="Nexora Hybrid RAG Studio",
        description="Interactive UI & API for the Hybrid RAG Pipeline (Dense + BM25 + RRF + Reranking).",
        version="1.0.0",
    )
    state = RAGServiceState(settings=settings)
    app.state.rag = state

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index():
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(index_path)

    @app.get("/api/status")
    def api_status():
        return state.get_status()

    @app.get("/api/documents")
    def api_list_documents():
        return {"documents": state.list_documents()}

    @app.post("/api/documents/upload")
    async def api_upload_documents(files: list[UploadFile] = File(...)):
        if not files:
            raise HTTPException(status_code=400, detail="No files provided.")

        state.settings.data_dir.mkdir(parents=True, exist_ok=True)
        uploaded: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for upload in files:
            raw_name = upload.filename or ""
            try:
                safe_name = _sanitize_filename(raw_name)
                content = await upload.read()
                if len(content) == 0:
                    raise ValueError("Uploaded file is empty.")
                if len(content) > MAX_UPLOAD_BYTES:
                    raise ValueError(f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

                target_path = (state.settings.data_dir / safe_name).resolve()
                if state.settings.data_dir.resolve() not in target_path.parents:
                    raise ValueError("Invalid target path.")

                target_path.write_bytes(content)
                uploaded.append(
                    {
                        "filename": safe_name,
                        "doc_type": EXTENSION_TO_DOC_TYPE[target_path.suffix.lower()],
                        "size_bytes": len(content),
                    }
                )
            except Exception as exc:
                errors.append({"filename": raw_name, "error": str(exc)})
            finally:
                await upload.close()

        if not uploaded and errors:
            raise HTTPException(status_code=400, detail={"message": "All uploads failed.", "errors": errors})

        with state.lock:
            state.ingestion_status = "needs_ingest"
            state.last_error = None

        return {
            "uploaded": uploaded,
            "errors": errors,
            "status": state.get_status(),
        }

    @app.delete("/api/documents/{filename}")
    def api_delete_document(filename: str):
        safe_name = Path(filename).name
        if safe_name != filename or safe_name.startswith("."):
            raise HTTPException(status_code=400, detail="Invalid filename.")

        target = (state.settings.data_dir / safe_name).resolve()
        if state.settings.data_dir.resolve() not in target.parents:
            raise HTTPException(status_code=400, detail="Invalid filename path.")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Document not found: {safe_name}")

        target.unlink()
        with state.lock:
            state.ingestion_status = "needs_ingest"
        return {"deleted": safe_name, "status": state.get_status()}

    @app.post("/api/ingest")
    def api_ingest():
        t0 = time.perf_counter()
        with state.lock:
            state.ingestion_status = "ingesting"
            state.last_error = None
            try:
                doc_count, chunks = ingest_directory(
                    data_dir=state.settings.data_dir,
                    output_path=state.settings.chunks_path,
                    max_chars=state.settings.max_chars,
                    overlap_chars=state.settings.overlap_chars,
                )
                per_file = Counter(c["source_file"] for c in chunks)
                state.ingestion_status = "ingested"
                state.last_ingested_at = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                state.ingestion_status = "error"
                state.last_error = str(exc)
                logger.exception("Ingestion failed")
                raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "document_count": doc_count,
            "chunk_count": len(chunks),
            "per_file_chunks": dict(sorted(per_file.items())),
            "duration_ms": elapsed_ms,
            "status": state.get_status(),
        }

    @app.post("/api/index")
    def api_index():
        t0 = time.perf_counter()
        with state.lock:
            state.ingestion_status = "indexing"
            state.last_error = None
            try:
                chunks = load_chunks_jsonl(state.settings.chunks_path)
                if not chunks:
                    raise ValueError("chunks.jsonl is empty. Ingest at least one non-empty document first.")

                embedder = create_embedding_provider(state.settings)
                texts = [f"{c.section_title}\n{c.text}" for c in chunks]
                vectors = embedder.embed_texts(texts)

                vector_store = create_vector_store(state.settings)
                vector_store.delete_all()
                vector_store.upsert(chunks, vectors)

                bm25 = BM25Retriever(k1=state.settings.bm25_k1, b=state.settings.bm25_b)
                bm25.index(chunks)
                bm25.save(state.settings.bm25_index_path)

                reranker = create_reranker(state.settings)
                llm = create_llm_provider(state.settings)

                state.embedder = embedder
                state.vector_store = vector_store
                state.bm25 = bm25
                state.reranker = reranker
                state.generator = GroundedGenerator(llm)
                state.retriever = HybridRetriever(
                    embedder=embedder,
                    vector_store=vector_store,
                    bm25_retriever=bm25,
                    reranker=reranker,
                    dense_top_k=state.settings.dense_top_k,
                    bm25_top_k=state.settings.bm25_top_k,
                    rrf_k=state.settings.rrf_k,
                    rerank_candidates=state.settings.rerank_candidates,
                )
                state._components_error = None
                state.ingestion_status = "ready"
                state.last_indexed_at = datetime.now(timezone.utc).isoformat()
            except FileNotFoundError as exc:
                state.ingestion_status = "error"
                state.last_error = str(exc)
                raise HTTPException(
                    status_code=409,
                    detail="chunks.jsonl not found. Click 'Ingest Documents' before building the index.",
                ) from exc
            except Exception as exc:
                state.ingestion_status = "error"
                state.last_error = str(exc)
                logger.exception("Indexing failed")
                raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "indexed_chunks": len(chunks),
            "vector_backend": vector_store.backend_name,
            "embedding_backend": f"{embedder.provider_name}:{embedder.model_name}",
            "embedding_dim": embedder.dimension,
            "duration_ms": elapsed_ms,
            "status": state.get_status(),
        }

    @app.post("/api/query")
    def api_query(req: QueryRequest):
        mode = req.mode.strip().lower()
        if mode not in VALID_MODES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid retrieval mode {req.mode!r}. Expected one of {VALID_MODES}.",
            )
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty.")

        retriever, generator = state.ensure_ready()
        filters = {"source_file": req.source_file} if req.source_file else None

        t0 = time.perf_counter()
        try:
            results = retriever.retrieve(
                query=question, mode=mode, top_k=req.top_k, filters=filters
            )
            retrieval_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            gen = generator.generate(question, results, retrieval_mode=mode)
            generation_ms = (time.perf_counter() - t1) * 1000.0
        except Exception as exc:
            logger.exception("Query failed")
            raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc

        payload = gen.to_dict()
        payload["retrieval_latency_ms"] = round(retrieval_ms, 2)
        payload["generation_latency_ms"] = round(generation_ms, 2)
        payload["total_latency_ms"] = round(retrieval_ms + generation_ms, 2)
        payload["backends"] = state.get_status()["backends"]
        return payload

    @app.post("/api/compare")
    def api_compare(req: CompareRequest):
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty.")

        retriever, _generator = state.ensure_ready()
        modes_output: dict[str, dict[str, Any]] = {}
        for mode in COMPARISON_MODES:
            t0 = time.perf_counter()
            results = retriever.retrieve(query=question, mode=mode, top_k=req.top_k)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            modes_output[mode] = {
                "latency_ms": elapsed_ms,
                "results": [r.to_dict() for r in results],
            }

        return {
            "question": question,
            "top_k": req.top_k,
            "backends": state.get_status()["backends"],
            "modes": modes_output,
        }

    @app.get("/api/eval/latest")
    def api_eval_latest():
        latest_path = state.settings.eval_results_dir / "latest_eval_report.json"
        if not latest_path.exists():
            return {"status": "not_run", "report": None}
        import json

        report = json.loads(latest_path.read_text(encoding="utf-8"))
        return {"status": "ok", "report": report}

    @app.post("/api/eval/run")
    def api_eval_run(req: EvalRunRequest):
        retriever, generator = state.ensure_ready()
        try:
            test_cases = load_test_cases(state.settings.eval_cases_path)
            report = evaluate_retrieval_and_generation(
                retriever=retriever,
                generator=generator,
                test_cases=test_cases,
                top_k=req.top_k,
            )
            report["backends"] = state.get_status()["backends"]
            if req.run_ragas:
                report["ragas"] = run_ragas_evaluation(report["details_by_mode"], state.settings)
            else:
                report["ragas"] = {
                    "status": "skipped",
                    "reason": "Ragas was not requested for this run. Enable 'Include Ragas' if installed with a judge LLM.",
                    "scores_by_mode": {},
                }
            save_eval_report(report, state.settings.eval_results_dir)
            return {"status": "ok", "report": report}
        except Exception as exc:
            logger.exception("Evaluation failed")
            raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc

    return app


app = create_app()
