-- ============================================================================
-- Migration 001: Initialize pgvector schema for Hybrid RAG Pipeline
--
-- Note: Update vector(384) to match your EMBEDDING_DIM before running if you
-- use a different model (e.g., 768 for nomic-embed-text, 1536 for OpenAI).
-- `sql/migrate.py` substitutes __EMBEDDING_DIM__ dynamically if run via CLI.
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    document_id     SERIAL PRIMARY KEY,
    source_file     TEXT NOT NULL UNIQUE,
    doc_type        TEXT NOT NULL,
    chunk_count     INTEGER NOT NULL DEFAULT 0,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,
    document_id     INTEGER REFERENCES documents(document_id) ON DELETE CASCADE,
    source_file     TEXT NOT NULL,
    doc_type        TEXT NOT NULL DEFAULT 'markdown',
    page_number     INTEGER NULL,
    section_title   TEXT NOT NULL,
    chunk_index     INTEGER NOT NULL,
    content         TEXT NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding       vector(384) NOT NULL,
    content_tsv     tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', coalesce(section_title, '') || ' ' || content)
                    ) STORED,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Fast approximate nearest neighbor (ANN) cosine similarity search.
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Optional PostgreSQL full-text search index (useful alongside Python BM25).
CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv
    ON chunks USING gin (content_tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_source_file
    ON chunks (source_file);

CREATE INDEX IF NOT EXISTS idx_chunks_metadata_gin
    ON chunks USING gin (metadata);

-- Tracks applied migrations for idempotent execution.
CREATE TABLE IF NOT EXISTS schema_migrations (
    version         TEXT PRIMARY KEY,
    applied_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
