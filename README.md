# RAG Pipeline with Hybrid Search

An end-to-end, modular, interview-ready **Retrieval-Augmented Generation (RAG)** system featuring multi-format ingestion, structure-aware chunking, PostgreSQL + `pgvector` dense storage, first-principles **Okapi BM25** lexical retrieval, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder reranking**, grounded LLM generation with **inline source citations**, and **Ragas + IR evaluation**.

All paid APIs are **optional**. Every model and storage layer uses a clean provider abstraction configured via environment variables (`.env`).

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Offline Ingestion Pipeline"]
        Docs["Source Docs\n(MD, HTML, DOCX, PDF)"] --> Parsers["src/parsers.py\nFormat Parsers"]
        Parsers --> Chunker["src/ingest.py\nStructure-Aware Chunking\n+ Metadata"]
        Chunker --> JSONL["chunks.jsonl"]
    end

    subgraph Indexing ["2. Dual Indexing"]
        JSONL --> Embedder["src/embeddings.py\nEmbeddingProvider\n(ST / Ollama / OpenAI / LocalHash)"]
        Embedder --> VectorDB["src/vector_store.py\nPgVectorStore (HNSW)\nor LocalNumpyVectorStore"]
        JSONL --> BM25Idx["src/bm25.py\nFirst-Principles BM25Okapi\n(artifacts/bm25_index.json)"]
    end

    subgraph Retrieval ["3. Online Hybrid Retrieval"]
        Q["User Query"] --> Dense["Dense Vector Search\n(Cosine Similarity)"]
        Q --> Lex["BM25 Lexical Search\n(Exact Terms + Identifiers)"]
        VectorDB --> Dense
        BM25Idx --> Lex
        Dense --> RRF["src/rrf.py\nReciprocal Rank Fusion\n(k = 60)"]
        Lex --> RRF
        RRF --> Rerank["src/reranker.py\nCrossEncoderReranker\n(or TokenOverlap Baseline)"]
    end

    subgraph Generation ["4. Grounded Generation & Evaluation"]
        Rerank --> Gen["src/generator.py\nGrounded Prompting +\nCitation Validation"]
        LLM["src/llm.py\nLLMProvider\n(Ollama / OpenAI-compat / Extractive)"] --> Gen
        Gen --> Out["Cited Answer [1][2]\n+ Provenance Metadata"]
        Eval["src/evaluate.py\nHit@K, Recall@K, MRR, NDCG@K\n+ Optional Ragas"] --> Compare["Dense vs BM25 vs\nHybrid vs Hybrid+Rerank"]
        Rerank --> Eval
    end
```

---

## Repository Structure

```text
hybrid-rag/
├── .env.example                  # Configuration template (never commit .env)
├── .gitignore
├── docker-compose.yml            # PostgreSQL 16 + pgvector service
├── requirements.txt              # Core verified Python dependencies
├── requirements-optional.txt     # Optional neural ML & Ragas dependencies
├── sql/
│   ├── 001_init.sql              # pgvector extension, tables, HNSW & GIN indexes
│   └── migrate.py                # Idempotent migration runner
├── data/                         # 8 Nexora Technologies sample docs
│   ├── api_documentation.md
│   ├── engineering_guide.md
│   ├── hr_policy.md
│   ├── reimbursement.md
│   ├── security_policy.md
│   ├── onboarding_handbook.html
│   ├── vendor_security_faq.docx
│   └── incident_playbook.pdf
├── scripts/
│   └── generate_sample_docs.py   # Deterministically generates DOCX & PDF samples
├── eval/
│   ├── test_cases.json           # 16 reproducible Q&A + refusal eval cases
│   └── results/                  # Actual JSON eval outputs
├── src/
│   ├── config.py                 # Env-driven Settings & validation
│   ├── models.py                 # DocumentSection, Chunk, RetrievalResult, Citation, GenerationResult
│   ├── logger.py                 # Structured stderr logger
│   ├── parsers.py                # Markdown, HTML, DOCX, PDF parsers
│   ├── ingest.py                 # Structure-aware chunker & JSONL exporter
│   ├── embeddings.py             # EmbeddingProvider ABC + 4 implementations
│   ├── vector_store.py           # VectorStore ABC + PgVectorStore & LocalNumpyVectorStore
│   ├── bm25.py                   # First-principles BM25Okapi engine
│   ├── rrf.py                    # Reciprocal Rank Fusion
│   ├── reranker.py               # CrossEncoder + TokenOverlap baseline + NoOp
│   ├── hybrid_retriever.py       # Unified dense / bm25 / hybrid / hybrid_rerank orchestrator
│   ├── llm.py                    # LLMProvider ABC + Ollama, OpenAI-compat, Extractive baseline
│   ├── generator.py              # Grounded prompt builder + inline citation validator
│   ├── evaluate.py               # IR metrics + optional Ragas evaluation
│   └── pipeline.py               # Unified CLI entry point
├── tests/                        # Unit + end-to-end integration tests
└── chunks.jsonl                  # Generated chunk corpus
```

---

## Installation

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Core Dependencies

```powershell
pip install -r requirements.txt
```

### 3. (Optional) Install Neural ML & Ragas Dependencies

```powershell
pip install -r requirements-optional.txt
```

> First-time neural runs download HuggingFace model weights (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`).

### 4. Configure Environment

```powershell
Copy-Item .env.example .env
```

Edit `.env` to choose your providers:

| Layer | Production / Local Neural Options | Offline Baseline (Zero Downloads/APIs) |
| --- | --- | --- |
| **Vector Store** | `pgvector` (PostgreSQL + `pgvector`) | `local` (`LocalNumpyVectorStore`) |
| **Embeddings** | `sentence-transformers` or `ollama` or `openai` | `local-hash` (BLAKE2b n-gram hashing) |
| **Reranker** | `cross-encoder` (`ms-marco-MiniLM-L-6-v2`) | `token-overlap` (lexical/heading heuristic) |
| **LLM** | `ollama` (`llama3.2:3b`) or `openai` (OpenAI-compat) | `extractive` (deterministic cited extraction) |

---

## PostgreSQL + pgvector Setup

Start PostgreSQL 16 with `pgvector` using Docker Compose:

```powershell
# Edit POSTGRES_PASSWORD in environment or docker-compose.yml first
$env:POSTGRES_PASSWORD="your-strong-password"
docker compose up -d
```

Set `DATABASE_URL` in `.env`, matching the password and `PG_EMBEDDING_DIM` (default `384`):

```env
VECTOR_STORE_BACKEND=pgvector
DATABASE_URL=postgresql://postgres:your-strong-password@localhost:5432/hybrid_rag
PG_EMBEDDING_DIM=384
```

Run idempotent migrations:

```powershell
python src/pipeline.py migrate
```

The schema ([sql/001_init.sql](sql/001_init.sql)) creates:
- `vector` extension
- `documents` table (provenance summary per file)
- `chunks` table (`embedding vector(N)`, `metadata JSONB`, generated `content_tsv tsvector`)
- `idx_chunks_embedding_hnsw` (`hnsw` cosine index, `m=16, ef_construction=64`)
- `idx_chunks_content_tsv` (`gin` full-text index)
- `idx_chunks_metadata_gin` (`gin` JSONB metadata index)
- `schema_migrations` tracking table

---

## Web Application (FastAPI + Interactive UI)

A modern, responsive web UI wraps the existing Python RAG pipeline via FastAPI (`src/api.py`) and static frontend assets (`web/index.html`, `web/styles.css`, `web/app.js`) with **no external CDN or build step required**.

Features:
- **Chat & Inline Citations**: Ask questions with retrieval mode selector (`Dense`, `BM25`, `Hybrid`, `Hybrid + Rerank`), `Top K`, and optional source-file filter. Click inline `[1]` citation chips to inspect and highlight the exact source chunk with score, page number, section breadcrumb, and RRF rank provenance.
- **Documents & Ingestion**: Drag-and-drop multi-file upload (`.pdf`, `.docx`, `.md`, `.html`), delete action, **Ingest Documents** button, **Build Index** button, live pipeline stepper, and indexed document/chunk/vector counts.
- **Compare Retrieval**: Side-by-side 4-column ranking comparison across Dense, BM25, Hybrid (RRF), and Hybrid + Rerank with latency.
- **Evaluation Dashboard**: Live `Run Evaluation` button, KPI cards, grouped bar charts for `Hit@K`, `Recall@K`, `MRR`, `NDCG@K`, keyword recall, latency chart, Ragas status box, full comparison table, and per-question breakdown.

### Launching the Web App Locally

**Option A — Offline mode (zero external services or downloads):**

```powershell
$env:VECTOR_STORE_BACKEND="local"
$env:EMBEDDING_PROVIDER="local-hash"
$env:RERANKER_PROVIDER="token-overlap"
$env:LLM_PROVIDER="extractive"

python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser (API docs available at `http://127.0.0.1:8000/docs`).

**Option B — Full stack (PostgreSQL + `pgvector` + Ollama / Sentence-Transformers):**

Configure `.env` (see below), ensure Docker/Postgres and Ollama are running, then:

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

---

## Usage (CLI Commands)

```powershell
# 0. Regenerate deterministic DOCX and PDF sample documents (optional; already committed)
python scripts/generate_sample_docs.py

# 1. Ingest MD, HTML, DOCX, PDF from data/ -> chunks.jsonl
python src/pipeline.py ingest

# 2. Apply pgvector SQL migrations (when using VECTOR_STORE_BACKEND=pgvector)
python src/pipeline.py migrate

# 3. Build vector embeddings + BM25 lexical index
python src/pipeline.py index --reset

# 4. Ask a grounded question with inline citations
python src/pipeline.py query "What is the dinner reimbursement limit for London?" --mode hybrid_rerank

# 5. Compare Dense vs BM25 vs Hybrid (RRF) vs Hybrid+Rerank side-by-side
python src/pipeline.py compare "What is the RTO for Tier 0 services in the incident playbook?"

# 6. Run IR evaluation (and Ragas if installed + judge configured)
python src/pipeline.py eval
# Or skip Ragas explicitly:
python src/pipeline.py eval --skip-ragas
```

You can also run the standalone Phase 1 ingestion CLI:

```powershell
python src/ingest.py --data-dir data --output chunks.jsonl --max-chars 1000 --overlap-chars 150
```

---

## Running Tests

```powershell
pytest -v
```

Tests cover:
- Multi-format ingestion (MD, HTML, DOCX, PDF), fenced code comment guard, empty/whitespace docs, long-section chunking, metadata integrity
- Deterministic embedding shapes, normalization, similarity ordering
- `LocalNumpyVectorStore` upsert/search/persistence/filtering/dimension checks + `PgVectorStore` validation
- BM25 tokenization, exact technical identifier matching, persistence
- RRF fusion math, consensus boosting, deduplication
- Reranking promotion and `NoOpReranker`
- Grounded generation, citation extraction, invalid citation flagging, refusal on missing context
- End-to-end pipeline over all 8 documents and 16 evaluation test cases

---

## External Requirements & Known Limitations

- **PostgreSQL + `pgvector`**: Requires a running PostgreSQL instance with the `pgvector` extension (e.g., via `docker compose up -d`). When Docker/PostgreSQL is not available, use `VECTOR_STORE_BACKEND=local`.
- **Neural Embeddings & Cross-Encoder**: Require `pip install -r requirements-optional.txt` and one-time HuggingFace weight downloads (or a running Ollama server).
- **Neural LLM & Ragas Evaluation**: Require either a local Ollama server (`ollama pull llama3.2:3b` and `ollama pull nomic-embed-text`) or an OpenAI-compatible API endpoint via `OPENAI_API_KEY` + `OPENAI_BASE_URL`. The offline `extractive` baseline is **not** a neural LLM and cannot act as a Ragas judge.
- **PDF Heading Detection**: Uses heuristic layout/text patterns (`pypdf`); scanned image-only PDFs require OCR (not implemented).
- **Character-Based Chunking**: Uses `max_chars` rather than model-specific tokenizer counts.
- **No Web UI / REST API Yet**: Exposed as a clean Python library and CLI; wrapping with FastAPI is a natural next extension.
