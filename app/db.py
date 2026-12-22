from __future__ import annotations

import logging
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings

logger = logging.getLogger(__name__)

connect_args = (
    {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
)
engine = create_engine(settings.DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _ensure_backward_compatible_columns() -> None:
    """Safely add newly introduced columns on existing databases without data loss."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    dialect = engine.dialect.name
    json_type = "JSON" if dialect == "sqlite" else "JSONB"
    ts_type = "DATETIME" if dialect == "sqlite" else "TIMESTAMPTZ"
    bool_default = "1" if dialect == "sqlite" else "TRUE"

    migrations: dict[str, list[tuple[str, str]]] = {
        "users": [
            ("full_name", "VARCHAR(120)"),
            ("is_active", f"BOOLEAN DEFAULT {bool_default}"),
            ("updated_at", ts_type),
        ],
        "documents": [
            ("file_type", "VARCHAR(16) DEFAULT '.pdf'"),
            ("file_size_bytes", "INTEGER DEFAULT 0"),
            ("chunk_count", "INTEGER DEFAULT 0"),
            ("content_hash", "VARCHAR(64)"),
            ("summary", "TEXT"),
        ],
        "chat_sessions": [
            ("document_ids", f"{json_type} DEFAULT '[]'"),
            ("updated_at", ts_type),
        ],
        "messages": [
            ("feedback", "VARCHAR(16)"),
            ("model_name", "VARCHAR(64)"),
        ],
    }

    with engine.begin() as conn:
        for table, columns in migrations.items():
            if table not in existing_tables:
                continue
            existing_cols = {c["name"] for c in inspector.get_columns(table)}
            for col_name, col_def in columns:
                if col_name not in existing_cols:
                    logger.info("Adding missing column %s.%s", table, col_name)
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}"))


def init_db() -> None:
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _ensure_backward_compatible_columns()


def check_db_health(db: Session) -> dict[str, str]:
    db.execute(text("SELECT 1"))
    return {"status": "ok", "dialect": engine.dialect.name}
