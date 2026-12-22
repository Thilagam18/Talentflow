"""SQLAlchemy engine and session management for the local SQLite database."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

import config
from src.database.models import Base


@lru_cache(maxsize=1)
def get_engine(database_url: str | None = None) -> Engine:
    """Create and cache a SQLAlchemy engine pointing to SQLite."""
    url = database_url or config.DATABASE_URL
    if url.startswith("sqlite:///"):
        config.ensure_directories()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, echo=False, future=True, connect_args=connect_args)


def SessionLocal() -> Session:
    """Create a new database session bound to the configured engine."""
    factory = sessionmaker(
        bind=get_engine(),
        autoflush=False,
        autocommit=False,
        future=True,
    )
    return factory()


def get_session() -> Iterator[Session]:
    """Yield a managed database session and ensure closure."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def init_db() -> None:
    """Initialize database tables once ORM models are registered."""
    Base.metadata.create_all(bind=get_engine())
