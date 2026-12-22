"""Cloud-ready cached data access, ML model loaders, and filter helpers.

Storage resolution order (never silently substitutes fake/sample data):
1. Local SQLite database (`data/talentflow.db`) — primary fast local mode.
2. Processed Parquet files (`data/processed/*.parquet`) — lightweight cloud mode.
3. Optional HTTPS download bootstrap via `TALENTFLOW_DATA_BASE_URL` (env var or
   `st.secrets`) — fetches verified processed Parquet / joblib artifacts on
   cold cloud startup (e.g., from a free GitHub Release).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import requests
import streamlit as st

import config
from src.analytics import skill_analytics
from src.database.database_manager import DatabaseManager
from src.models.model_preprocessing import SAVED_MODELS_DIR, load_artifact
from src.recommendations import skill_gap

logger = logging.getLogger(__name__)

_JOB_COLUMNS: tuple[str, ...] = (
    "job_id",
    "source_key",
    "title",
    "normalized_title",
    "company_name",
    "ats_name",
    "industry",
    "employment_type",
    "work_model",
    "experience_level",
    "country",
    "country_iso2",
    "city",
    "date_posted",
    "year_month",
    "snapshot_period",
    "salary_min_raw",
    "salary_max_raw",
    "salary_currency_raw",
    "salary_frequency_raw",
    "skills_required_raw",
)

_MAX_DOWNLOAD_BYTES: int = 250 * 1024 * 1024  # 250 MB safety cap


def _get_db() -> DatabaseManager:
    return DatabaseManager(config.DATABASE_PATH)


def db_available() -> bool:
    return config.DATABASE_PATH.exists() and config.DATABASE_PATH.stat().st_size > 0


def _get_data_base_url() -> Optional[str]:
    """Read optional HTTPS asset base URL from environment or Streamlit secrets."""
    url = os.getenv("TALENTFLOW_DATA_BASE_URL", "").strip()
    if not url:
        try:
            url = str(st.secrets.get("TALENTFLOW_DATA_BASE_URL", "")).strip()
        except Exception:
            url = ""
    if not url:
        return None
    if not url.lower().startswith("https://"):
        logger.warning("Ignoring non-HTTPS TALENTFLOW_DATA_BASE_URL: %s", url)
        return None
    return url.rstrip("/")


def _download_asset_if_missing(dest: Path) -> bool:
    """Download a missing processed Parquet or joblib asset from configured HTTPS URL."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    base_url = _get_data_base_url()
    if not base_url:
        return False
    url = f"{base_url}/{dest.name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        logger.info("Fetching cloud asset: %s", url)
        with requests.get(url, stream=True, timeout=90) as resp:
            resp.raise_for_status()
            written = 0
            with tmp.open("wb") as handle:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        written += len(chunk)
                        if written > _MAX_DOWNLOAD_BYTES:
                            raise ValueError(f"Asset exceeds {_MAX_DOWNLOAD_BYTES} byte safety cap.")
                        handle.write(chunk)
        tmp.replace(dest)
        return True
    except Exception as exc:
        logger.exception("Failed downloading cloud asset %s: %s", url, exc)
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False


def get_storage_mode() -> str:
    """Report the active data storage backend honestly for sidebar display."""
    if db_available():
        return "SQLite (local)"
    if (config.PROCESSED_DATA_DIR / "jobs.parquet").exists():
        return "Parquet (cloud)"
    if _get_data_base_url():
        return "External HTTPS URL"
    return "Data missing"


def _load_table(table_name: str, *, columns: Optional[tuple[str, ...]] = None) -> pd.DataFrame:
    """Load a table from SQLite first, falling back cleanly to processed Parquet."""
    if db_available():
        col_sql = ", ".join(columns) if columns else "*"
        try:
            return _get_db().query(f"SELECT {col_sql} FROM {table_name}")
        except Exception as exc:
            logger.exception("SQLite query failed for '%s': %s", table_name, exc)

    parquet_path = config.PROCESSED_DATA_DIR / f"{table_name}.parquet"
    if not parquet_path.exists():
        _download_asset_if_missing(parquet_path)
    if not parquet_path.exists():
        return pd.DataFrame()

    try:
        if columns:
            return pd.read_parquet(parquet_path, columns=list(columns))
        return pd.read_parquet(parquet_path)
    except Exception as exc:
        logger.exception("Parquet read failed for '%s': %s", parquet_path, exc)
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner="Loading workforce dataset...")
def load_jobs() -> pd.DataFrame:
    """Load analytical columns of `jobs` (omits bulky description text)."""
    return _load_table("jobs", columns=_JOB_COLUMNS)


@st.cache_data(ttl=3600, show_spinner="Loading skills taxonomy...")
def load_skills() -> pd.DataFrame:
    return _load_table("skills")


@st.cache_data(ttl=3600, show_spinner="Loading job-skill links...")
def load_job_skills() -> pd.DataFrame:
    return _load_table("job_skills", columns=("job_id", "skill_id", "source_key"))


@st.cache_data(ttl=3600, show_spinner="Loading occupations...")
def load_occupations() -> pd.DataFrame:
    return _load_table("occupations")


@st.cache_data(ttl=3600, show_spinner="Loading occupation-skill matrix...")
def load_occupation_skills() -> pd.DataFrame:
    return _load_table("occupation_skills")


@st.cache_data(ttl=3600, show_spinner="Loading salary records...")
def load_salary_records() -> pd.DataFrame:
    return _load_table("salary_records")


@st.cache_data(ttl=3600, show_spinner="Loading monthly demand diagnostics...")
def load_monthly_demand() -> pd.DataFrame:
    return _load_table("monthly_demand")


@st.cache_data(ttl=3600)
def load_dataset_sources() -> pd.DataFrame:
    if db_available():
        try:
            return _get_db().query("SELECT * FROM dataset_sources")
        except Exception as exc:
            logger.exception("Failed to load dataset_sources from SQLite: %s", exc)
    if config.PROVENANCE_MANIFEST_PATH.exists():
        try:
            manifest = json.loads(config.PROVENANCE_MANIFEST_PATH.read_text(encoding="utf-8"))
            return pd.DataFrame(manifest.get("datasets", []))
        except Exception as exc:
            logger.warning("Failed to parse provenance_manifest.json: %s", exc)
    return pd.DataFrame()


@st.cache_data(ttl=3600)
def load_table_counts() -> Dict[str, int]:
    if not db_available():
        return {}
    try:
        return _get_db().get_table_counts()
    except Exception as exc:
        logger.exception("Failed to read table counts: %s", exc)
        return {}


@st.cache_data(ttl=3600, show_spinner="Building role skill profiles...")
def get_cached_role_profiles(
    min_postings: int = 15,
    country: Optional[str] = None,
) -> Dict[str, Dict[str, object]]:
    return skill_gap.build_role_skill_profiles(
        load_jobs(),
        load_job_skills(),
        load_skills(),
        min_postings=min_postings,
        country=country,
        max_skills_per_role=20,
    )


@st.cache_data(ttl=3600)
def get_cached_onet_profiles() -> Dict[str, Dict[str, object]]:
    return skill_gap.build_onet_role_profiles(
        load_occupations(), load_occupation_skills(), max_skills_per_role=20
    )


@st.cache_data(ttl=3600)
def get_cached_recognized_skills(top_n: int = 600) -> Tuple[List[str], Set[str]]:
    skills_df = load_skills()
    names = skill_gap.get_recognized_skills(skills_df, min_mentions=2, top_n=top_n)
    all_keys = (
        set(skills_df["skill_key"].dropna().astype(str).unique())
        if not skills_df.empty and "skill_key" in skills_df.columns
        else set()
    )
    return names, all_keys


@st.cache_data(ttl=3600, show_spinner="Computing skill co-occurrence pairs...")
def get_cached_cooccurrence(top_skills_pool: int = 25, top_pairs: int = 20) -> pd.DataFrame:
    return skill_analytics.skill_cooccurrence(
        load_job_skills(),
        load_skills(),
        top_skills_pool=top_skills_pool,
        top_pairs=top_pairs,
    )


def _load_model_bundle(filename: str) -> Optional[Dict[str, object]]:
    target = SAVED_MODELS_DIR / filename
    if not target.exists():
        _download_asset_if_missing(target)
    if not target.exists():
        return None
    try:
        return load_artifact(filename)
    except Exception as exc:
        logger.exception("Could not load model artifact %s: %s", filename, exc)
        return None


@st.cache_resource
def load_salary_model_bundle() -> Optional[Dict[str, object]]:
    return _load_model_bundle("salary_predictor_usd.joblib")


@st.cache_resource
def load_clustering_model_bundle() -> Optional[Dict[str, object]]:
    return _load_model_bundle("job_role_clustering.joblib")


@st.cache_data(ttl=3600)
def load_json_report(filename: str) -> Dict[str, object]:
    path = config.BASE_DIR / "reports" / filename
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse %s: %s", path, exc)
        return {}


def apply_job_filters(
    jobs_df: pd.DataFrame,
    *,
    source_key: Optional[str] = None,
    countries: Optional[List[str]] = None,
    role_query: Optional[str] = None,
    employment_types: Optional[List[str]] = None,
    work_models: Optional[List[str]] = None,
    experience_levels: Optional[List[str]] = None,
    year_month_range: Optional[Tuple[str, str]] = None,
) -> pd.DataFrame:
    """Apply reusable sidebar/page filters safely without mutating cached frames."""
    if jobs_df.empty:
        return jobs_df
    mask = pd.Series(True, index=jobs_df.index)
    if source_key and source_key != "All Sources" and "source_key" in jobs_df.columns:
        mask &= jobs_df["source_key"] == source_key
    if countries and "country" in jobs_df.columns:
        mask &= jobs_df["country"].isin(countries)
    if role_query and role_query.strip() and "normalized_title" in jobs_df.columns:
        q = role_query.strip().lower()
        mask &= jobs_df["normalized_title"].fillna("").str.lower().str.contains(q, regex=False)
    if employment_types and "employment_type" in jobs_df.columns:
        mask &= jobs_df["employment_type"].isin(employment_types)
    if work_models and "work_model" in jobs_df.columns:
        mask &= jobs_df["work_model"].isin(work_models)
    if experience_levels and "experience_level" in jobs_df.columns:
        mask &= jobs_df["experience_level"].isin(experience_levels)
    if year_month_range and "year_month" in jobs_df.columns:
        lo, hi = year_month_range
        mask &= jobs_df["year_month"].notna() & (jobs_df["year_month"] >= lo) & (jobs_df["year_month"] <= hi)
    return jobs_df.loc[mask]
