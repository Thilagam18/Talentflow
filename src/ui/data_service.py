"""High-performance cloud-ready data service with zero-copy caching.

Optimizations applied:
1. Prefers columnar Parquet reads (`~0.63s` for 406k rows) over SQLite row
   decoding (`~3.67s`), while keeping SQLite seamless fallback & provenance.
2. Uses `@st.cache_resource` for immutable base DataFrames to eliminate heavy
   pickle/unpickle serialization glitches on every widget click.
3. Caches pre-aggregated KPIs, filter options, heatmaps, co-occurrence, salary
   cohorts, and role profiles via `@st.cache_data` for near-instant switching.
4. Supports optional HTTPS asset bootstrap (`TALENTFLOW_DATA_BASE_URL`) for
   free Streamlit Community Cloud deployments.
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
from src.analytics import (
    employment_analytics,
    salary_analytics,
    skill_analytics,
    workforce_analytics,
)
from src.database.database_manager import DatabaseManager
from src.models.model_preprocessing import SAVED_MODELS_DIR, load_artifact
from src.recommendations import skill_gap

logger = logging.getLogger(__name__)

# Clean, flicker-free Plotly configuration (hides noisy floating toolbar jitter)
PLOTLY_CONFIG: Dict[str, object] = {
    "displayModeBar": False,
    "responsive": True,
}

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

_MAX_DOWNLOAD_BYTES: int = 250 * 1024 * 1024


def _get_db() -> DatabaseManager:
    return DatabaseManager(config.DATABASE_PATH)


def db_available() -> bool:
    return config.DATABASE_PATH.exists() and config.DATABASE_PATH.stat().st_size > 0


def _get_data_base_url() -> Optional[str]:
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
    pq_ok = (config.PROCESSED_DATA_DIR / "jobs.parquet").exists()
    db_ok = db_available()
    if pq_ok and db_ok:
        return "Parquet + SQLite (fast)"
    if db_ok:
        return "SQLite (local)"
    if pq_ok:
        return "Parquet (cloud)"
    if _get_data_base_url():
        return "External HTTPS URL"
    return "Data missing"


def _load_table(table_name: str, *, columns: Optional[tuple[str, ...]] = None) -> pd.DataFrame:
    """Prefer columnar Parquet for 5.8x faster loads; fall back cleanly to SQLite."""
    parquet_path = config.PROCESSED_DATA_DIR / f"{table_name}.parquet"
    if parquet_path.exists():
        try:
            if columns:
                return pd.read_parquet(parquet_path, columns=list(columns))
            return pd.read_parquet(parquet_path)
        except Exception as exc:
            logger.exception("Parquet read failed for '%s': %s", parquet_path, exc)

    if db_available():
        col_sql = ", ".join(columns) if columns else "*"
        try:
            return _get_db().query(f"SELECT {col_sql} FROM {table_name}")
        except Exception as exc:
            logger.exception("SQLite query failed for '%s': %s", table_name, exc)

    if _download_asset_if_missing(parquet_path):
        try:
            if columns:
                return pd.read_parquet(parquet_path, columns=list(columns))
            return pd.read_parquet(parquet_path)
        except Exception as exc:
            logger.exception("Downloaded Parquet read failed for '%s': %s", parquet_path, exc)

    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Zero-Copy Immutable Base Tables (@st.cache_resource — NEVER mutate!)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading workforce dataset...")
def load_jobs() -> pd.DataFrame:
    return _load_table("jobs", columns=_JOB_COLUMNS)


@st.cache_resource(show_spinner=False)
def load_skills() -> pd.DataFrame:
    return _load_table("skills")


@st.cache_resource(show_spinner=False)
def load_job_skills() -> pd.DataFrame:
    return _load_table("job_skills", columns=("job_id", "skill_id", "source_key"))


@st.cache_resource(show_spinner=False)
def load_occupations() -> pd.DataFrame:
    return _load_table("occupations")


@st.cache_resource(show_spinner=False)
def load_occupation_skills() -> pd.DataFrame:
    return _load_table("occupation_skills")


@st.cache_resource(show_spinner=False)
def load_salary_records() -> pd.DataFrame:
    return _load_table("salary_records")


@st.cache_resource(show_spinner=False)
def load_monthly_demand() -> pd.DataFrame:
    return _load_table("monthly_demand")


@st.cache_data(ttl=3600, show_spinner=False)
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


# ---------------------------------------------------------------------------
# Pre-Aggregated Cached Views (Instant Widget & Page Switching)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def get_workforce_filter_options() -> Dict[str, List[str]]:
    jobs = load_jobs()
    if jobs.empty:
        return {"sources": [], "countries": [], "work_models": [], "emp_types": [], "exp_levels": [], "months": []}
    return {
        "sources": ["All Sources"] + sorted(jobs["source_key"].dropna().unique().tolist()),
        "countries": sorted(jobs.loc[jobs["country_iso2"].notna(), "country"].dropna().unique().tolist()),
        "work_models": sorted(jobs["work_model"].dropna().unique().tolist()),
        "emp_types": jobs["employment_type"].dropna().value_counts().head(12).index.tolist(),
        "exp_levels": sorted(jobs["experience_level"].dropna().unique().tolist()),
        "months": sorted(jobs["year_month"].dropna().unique().tolist()),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def compute_overview_bundle(
    source_key: str,
    countries: Tuple[str, ...],
    role_query: str,
    employment_types: Tuple[str, ...],
    work_models: Tuple[str, ...],
    experience_levels: Tuple[str, ...],
    ym_range: Optional[Tuple[str, str]],
) -> Dict[str, object]:
    """Compute and cache every Workforce Overview metric & chart table at once."""
    filtered = apply_job_filters(
        load_jobs(),
        source_key=source_key,
        countries=list(countries) if countries else None,
        role_query=role_query,
        employment_types=list(employment_types) if employment_types else None,
        work_models=list(work_models) if work_models else None,
        experience_levels=list(experience_levels) if experience_levels else None,
        year_month_range=ym_range,
    )
    if filtered.empty:
        return {"empty": True}
    ind_df, ind_meta = workforce_analytics.jobs_by_industry(filtered, top_n=15)
    return {
        "empty": False,
        "kpis": workforce_analytics.compute_workforce_kpis(filtered),
        "countries_df": workforce_analytics.jobs_by_country(filtered, top_n=60, iso_only=True),
        "roles_df": workforce_analytics.top_job_roles(filtered, top_n=15),
        "companies_df": workforce_analytics.top_companies(filtered, top_n=15),
        "wm_df": workforce_analytics.work_model_distribution(filtered),
        "emp_df": workforce_analytics.employment_type_distribution(filtered, top_n=10),
        "ind_df": ind_df,
        "ind_meta": ind_meta,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_top_skills(top_n: int = 20, skill_type: Optional[str] = None) -> pd.DataFrame:
    return skill_analytics.top_demanded_skills(
        load_skills(), load_job_skills(), load_jobs(), top_n=top_n, skill_type=skill_type
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_skill_heatmaps() -> Tuple[pd.DataFrame, pd.DataFrame]:
    jobs, js, skills = load_jobs(), load_job_skills(), load_skills()
    return (
        skill_analytics.skills_by_job_role(jobs, js, skills, top_roles=10, top_skills=15),
        skill_analytics.skills_by_country(jobs, js, skills, top_countries=10, top_skills=15),
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_country_skills(country: str, top_skills: int = 15) -> pd.DataFrame:
    return skill_analytics.skills_by_country(
        load_jobs(), load_job_skills(), load_skills(), country=country, top_skills=top_skills
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_cooccurrence(top_skills_pool: int = 25, top_pairs: int = 20) -> pd.DataFrame:
    return skill_analytics.skill_cooccurrence(
        load_job_skills(), load_skills(), top_skills_pool=top_skills_pool, top_pairs=top_pairs
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_onet_summary(top_n: int = 15) -> Dict[str, pd.DataFrame]:
    return skill_analytics.occupation_skill_distribution(
        load_occupations(), load_occupation_skills(), top_n=top_n
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_emerging_feasibility() -> Dict[str, object]:
    return skill_analytics.check_emerging_skills_feasibility(load_jobs(), load_job_skills())


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_trend_feasibility() -> Dict[str, object]:
    return employment_analytics.assess_trend_feasibility(load_monthly_demand(), load_jobs())


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_trend_comparison(dim_pick: str) -> pd.DataFrame:
    return employment_analytics.compare_posting_volume_by_dimension(
        load_jobs(),
        dimension=dim_pick,
        source_key="headcountlabs_subset",
        top_n=5,
        start_month="2025-07",
        end_month="2026-10",
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_salary_coverage() -> Dict[str, object]:
    return salary_analytics.salary_coverage_summary(load_jobs(), load_salary_records())


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_salary_view(currency: str, min_n: int, sort_opt: str) -> Dict[str, object]:
    jobs, sal = load_jobs(), load_salary_records()
    cohort_df, dist_meta = salary_analytics.salary_distribution(sal, currency=currency, apply_outlier_bounds=True)
    roles_sal, _ = salary_analytics.salary_by_job_role(
        jobs, sal, currency=currency, min_sample_size=min_n, top_n=18, sort_by=sort_opt
    )
    c_sal, _ = salary_analytics.salary_by_country(jobs, sal, currency=currency, min_sample_size=min_n, top_n=15)
    sk_sal, _ = salary_analytics.salary_by_skill(
        jobs, load_job_skills(), load_skills(), sal, currency=currency, min_sample_size=min_n, top_n=20
    )
    return {
        "cohort_df": cohort_df,
        "dist_meta": dist_meta,
        "roles_sal": roles_sal,
        "country_sal": c_sal,
        "skill_sal": sk_sal,
    }


@st.cache_data(ttl=3600, show_spinner=False)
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


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_onet_profiles() -> Dict[str, Dict[str, object]]:
    return skill_gap.build_onet_role_profiles(
        load_occupations(), load_occupation_skills(), max_skills_per_role=20
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_recognized_skills(top_n: int = 600) -> Tuple[List[str], Set[str]]:
    skills_df = load_skills()
    names = skill_gap.get_recognized_skills(skills_df, min_mentions=2, top_n=top_n)
    all_keys = (
        set(skills_df["skill_key"].dropna().astype(str).unique())
        if not skills_df.empty and "skill_key" in skills_df.columns
        else set()
    )
    return names, all_keys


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


@st.cache_resource(show_spinner=False)
def load_salary_model_bundle() -> Optional[Dict[str, object]]:
    return _load_model_bundle("salary_predictor_usd.joblib")


@st.cache_resource(show_spinner=False)
def load_clustering_model_bundle() -> Optional[Dict[str, object]]:
    return _load_model_bundle("job_role_clustering.joblib")


@st.cache_data(ttl=3600, show_spinner=False)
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
