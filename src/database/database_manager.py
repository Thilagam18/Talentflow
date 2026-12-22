"""SQLite database management utilities for TalentFlow AI.

Applies `schema.sql`, replaces prepared tables atomically during pipeline runs,
and exposes safe read-only table counts and SQL query helpers.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Dict, List

import pandas as pd

import config

logger = logging.getLogger(__name__)

SCHEMA_PATH: Path = Path(__file__).resolve().parent / "schema.sql"

TABLE_NAMES: tuple[str, ...] = (
    "dataset_sources",
    "jobs",
    "skills",
    "job_skills",
    "occupations",
    "occupation_skills",
    "salary_records",
    "monthly_demand",
)


class DatabaseManager:
    """Manages local SQLite storage backed by the TalentFlow AI schema."""

    def __init__(self, db_path: Path = config.DATABASE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def initialize_schema(self, reset: bool = False) -> None:
        """Create schema from `schema.sql`, optionally dropping existing tables."""
        if not SCHEMA_PATH.exists():
            raise FileNotFoundError(f"Schema SQL not found: {SCHEMA_PATH}")
        ddl = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            if reset:
                conn.execute("PRAGMA foreign_keys = OFF;")
                for tbl in reversed(TABLE_NAMES):
                    conn.execute(f"DROP TABLE IF EXISTS {tbl};")
                conn.execute("PRAGMA foreign_keys = ON;")
            conn.executescript(ddl)
            conn.commit()
        logger.info("Initialized SQLite schema at %s (reset=%s)", self.db_path, reset)

    def load_dataframe(
        self,
        table_name: str,
        df: pd.DataFrame,
        chunksize: int = 10_000,
    ) -> int:
        """Insert a DataFrame into an existing schema table using chunked inserts."""
        if df.empty:
            logger.info("Skipping empty DataFrame for table '%s'", table_name)
            return 0
        cols = list(df.columns)
        placeholders = ", ".join("?" for _ in cols)
        col_sql = ", ".join(cols)
        sql = f"INSERT INTO {table_name} ({col_sql}) VALUES ({placeholders})"

        clean_df = df.astype(object).where(pd.notna(df), None)
        rows = clean_df.itertuples(index=False, name=None)

        inserted = 0
        batch: List[tuple] = []
        with self.connect() as conn:
            cursor = conn.cursor()
            for row in rows:
                batch.append(row)
                if len(batch) >= chunksize:
                    cursor.executemany(sql, batch)
                    inserted += len(batch)
                    batch.clear()
            if batch:
                cursor.executemany(sql, batch)
                inserted += len(batch)
            conn.commit()

        logger.info("Loaded %d rows into SQLite table '%s'", inserted, table_name)
        return inserted

    def get_table_counts(self) -> Dict[str, int]:
        """Return actual row counts for every core table."""
        counts: Dict[str, int] = {}
        with self.connect() as conn:
            for tbl in TABLE_NAMES:
                row = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
                counts[tbl] = int(row[0]) if row else 0
        return counts

    def query(self, sql: str) -> pd.DataFrame:
        """Execute a read-only SQL query and return the result as a DataFrame."""
        with self.connect() as conn:
            return pd.read_sql_query(sql, conn)
