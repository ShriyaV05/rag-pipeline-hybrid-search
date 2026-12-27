"""FastAPI backend tests verifying upload -> ingest -> index -> query -> compare -> eval."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import create_app
from src.config import PROJECT_ROOT, Settings


def _make_test_client(tmp_path: Path) -> TestClient:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    settings = Settings(
        data_dir=data_dir,
        chunks_path=tmp_path / "chunks.jsonl",
        vector_index_path=tmp_path / "artifacts" / "vec.npz",
        vector_meta_path=tmp_path / "artifacts" / "meta.json",
        bm25_index_path=tmp_path / "artifacts" / "bm25.json",
        eval_cases_path=PROJECT_ROOT / "eval" / "test_cases.json",
        eval_results_dir=tmp_path / "eval_results",
        vector_store_backend="local",
        embedding_provider="local-hash",
        embedding_dim=384,
        reranker_provider="token-overlap",
        llm_provider="extractive",
    )
    return TestClient(create_app(settings=settings))


def test_web_ui_and_static_assets_served(tmp_path: Path):
    client = _make_test_client(tmp_path)
    assert client.get("/").status_code == 200
    assert "Hybrid RAG" in client.get("/").text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_query_before_index_returns_409(tmp_path: Path):
    client = _make_test_client(tmp_path)
    res = client.post("/api/query", json={"question": "What is annual leave?", "mode": "hybrid_rerank"})
    assert res.status_code == 409


def test_upload_validation_rejects_unsupported_extension(tmp_path: Path):
    client = _make_test_client(tmp_path)
    res = client.post(
        "/api/documents/upload",
        files=[("files", ("evil.exe", b"MZ123", "application/octet-stream"))],
    )
    assert res.status_code == 400


def test_full_api_workflow_upload_ingest_index_query_compare_delete(tmp_path: Path):
    client = _make_test_client(tmp_path)

    # 1. Upload Markdown + HTML
    md_bytes = (
        b"# Travel Addendum\n\n"
        b"## Airport Lounge Access\n\n"
        b"Gold-tier travelers may expense one airport lounge day pass up to $55 per international trip.\n"
    )
    html_bytes = (
        b"<html><body><main><h1>Remote Work Equipment</h1>"
        b"<p>Employees receive a $750 home office stipend once upon joining.</p>"
        b"</main></body></html>"
    )
    up = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("travel_addendum.md", md_bytes, "text/markdown")),
            ("files", ("remote_setup.html", html_bytes, "text/html")),
        ],
    )
    assert up.status_code == 200
    assert len(up.json()["uploaded"]) == 2
    assert up.json()["status"]["document_count"] == 2

    # 2. Ingest
    ing = client.post("/api/ingest")
    assert ing.status_code == 200
    assert ing.json()["document_count"] == 2
    assert ing.json()["chunk_count"] >= 2

    # 3. Index
    idx = client.post("/api/index")
    assert idx.status_code == 200
    assert idx.json()["indexed_chunks"] == ing.json()["chunk_count"]
    assert idx.json()["status"]["index_ready"] is True

    # 4. Query in each mode
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        q = client.post(
            "/api/query",
            json={
                "question": "What is the airport lounge day pass limit?",
                "mode": mode,
                "top_k": 3,
            },
        )
        assert q.status_code == 200
        body = q.json()
        assert body["grounded"] is True
        assert "$55" in body["answer"]
        assert body["valid_citation_markers"]
        assert body["contexts"]

    # 5. Compare all 4 modes
    cmp = client.post(
        "/api/compare",
        json={"question": "home office stipend remote work", "top_k": 2},
    )
    assert cmp.status_code == 200
    assert set(cmp.json()["modes"].keys()) == {"dense", "bm25", "hybrid", "hybrid_rerank"}

    # 6. Eval endpoint (uses golden test cases; handles missing docs gracefully without crashing)
    ev = client.post("/api/eval/run", json={"top_k": 3, "run_ragas": False})
    assert ev.status_code == 200
    assert ev.json()["report"]["ragas"]["status"] == "skipped"
    latest = client.get("/api/eval/latest")
    assert latest.status_code == 200
    assert latest.json()["status"] == "ok"

    # 7. Delete document & block path traversal
    assert client.delete("/api/documents/..%2Fsecret.txt").status_code in (400, 404)
    deleted = client.delete("/api/documents/travel_addendum.md")
    assert deleted.status_code == 200
    assert deleted.json()["status"]["document_count"] == 1
