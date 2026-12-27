"""Idempotent SQL migration runner for PostgreSQL + pgvector."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings  # noqa: E402
from src.logger import get_logger  # noqa: E402

SQL_DIR = Path(__file__).resolve().parent
VECTOR_DIM_RE = re.compile(r"vector\(\d+\)")


def apply_migrations(database_url: str, embedding_dim: int) -> list[str]:
    """Apply all pending *.sql migrations inside sql/ in sorted order."""
    if not database_url:
        raise ValueError(
            "DATABASE_URL is not configured. Copy .env.example to .env and set DATABASE_URL."
        )
    if embedding_dim <= 0:
        raise ValueError(f"embedding_dim must be positive, got {embedding_dim}.")

    import psycopg  # Lazy import so non-DB commands work without psycopg installed

    logger = get_logger("migrate")
    migration_files = sorted(SQL_DIR.glob("*.sql"))
    applied_now: list[str] = []

    with psycopg.connect(database_url, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version    TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute("SELECT version FROM schema_migrations;")
            already_applied = {row[0] for row in cur.fetchall()}

            for sql_path in migration_files:
                version = sql_path.name
                if version in already_applied:
                    logger.info("Skipping already applied migration: %s", version)
                    continue

                sql_text = sql_path.read_text(encoding="utf-8")
                sql_text = VECTOR_DIM_RE.sub(f"vector({embedding_dim})", sql_text)
                logger.info(
                    "Applying migration %s (vector dim=%d)...", version, embedding_dim
                )
                cur.execute(sql_text)
                cur.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s) ON CONFLICT DO NOTHING;",
                    (version,),
                )
                applied_now.append(version)

        conn.commit()

    return applied_now


def main() -> int:
    settings = load_settings()
    logger = get_logger("migrate", settings.log_level)
    applied = apply_migrations(settings.database_url, settings.pg_embedding_dim)
    if applied:
        logger.info("Applied %d migration(s): %s", len(applied), ", ".join(applied))
    else:
        logger.info("Database schema is already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
