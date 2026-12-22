"""Descriptive workforce analytics built strictly on real processed job data.

All functions return structured DataFrames or dictionaries, tolerate empty
DataFrames and missing optional columns safely, and avoid mixing sources or
hiding coverage gaps.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd


def _filter_source(df: pd.DataFrame, source_key: Optional[str]) -> pd.DataFrame:
    if df.empty or source_key is None or "source_key" not in df.columns:
        return df
    return df.loc[df["source_key"] == source_key]


def _require_columns(df: pd.DataFrame, cols: tuple[str, ...]) -> bool:
    return not df.empty and all(col in df.columns for col in cols)


def compute_workforce_kpis(
    jobs_df: pd.DataFrame,
    source_key: Optional[str] = None,
) -> Dict[str, object]:
    """Compute core workforce summary KPIs with explicit coverage metrics."""
    df = _filter_source(jobs_df, source_key)
    if df.empty:
        return {
            "total_postings": 0,
            "unique_companies": 0,
            "unique_countries_iso2": 0,
            "unique_countries_all": 0,
            "unique_roles": 0,
            "sources_count": 0,
            "work_model_coverage_pct": 0.0,
            "industry_coverage_pct": 0.0,
            "top_role": None,
            "top_country": None,
        }

    total = int(len(df))
    iso_countries = (
        int(df["country_iso2"].dropna().nunique()) if "country_iso2" in df.columns else 0
    )
    all_countries = (
        int(df["country"].dropna().nunique()) if "country" in df.columns else 0
    )
    companies = (
        int(df["company_name"].dropna().nunique()) if "company_name" in df.columns else 0
    )
    roles = (
        int(df["normalized_title"].dropna().nunique())
        if "normalized_title" in df.columns
        else 0
    )
    sources = (
        int(df["source_key"].dropna().nunique()) if "source_key" in df.columns else 0
    )
    wm_cov = (
        round(float(df["work_model"].notna().mean() * 100), 2)
        if "work_model" in df.columns
        else 0.0
    )
    ind_cov = (
        round(float(df["industry"].notna().mean() * 100), 2)
        if "industry" in df.columns
        else 0.0
    )
    top_role_s = (
        df["normalized_title"].dropna().value_counts()
        if "normalized_title" in df.columns
        else pd.Series(dtype=int)
    )
    country_col = "country" if "country" in df.columns else None
    top_country_s = (
        df.loc[df["country_iso2"].notna(), country_col].dropna().value_counts()
        if country_col and "country_iso2" in df.columns
        else (df[country_col].dropna().value_counts() if country_col else pd.Series(dtype=int))
    )

    return {
        "total_postings": total,
        "unique_companies": companies,
        "unique_countries_iso2": iso_countries,
        "unique_countries_all": all_countries,
        "unique_roles": roles,
        "sources_count": sources,
        "work_model_coverage_pct": wm_cov,
        "industry_coverage_pct": ind_cov,
        "top_role": str(top_role_s.index[0]) if not top_role_s.empty else None,
        "top_country": str(top_country_s.index[0]) if not top_country_s.empty else None,
    }


def _ranked_counts(
    df: pd.DataFrame,
    column: str,
    label_name: str,
    top_n: int,
    *,
    dropna: bool = True,
) -> pd.DataFrame:
    if df.empty or column not in df.columns:
        return pd.DataFrame(columns=[label_name, "posting_count", "share_pct"])
    series = df[column].dropna() if dropna else df[column].fillna("Not Specified")
    if series.empty:
        return pd.DataFrame(columns=[label_name, "posting_count", "share_pct"])
    total = len(series)
    counts = series.value_counts().head(top_n).reset_index()
    counts.columns = [label_name, "posting_count"]
    counts["posting_count"] = counts["posting_count"].astype(int)
    counts["share_pct"] = ((counts["posting_count"] / total) * 100).round(2)
    return counts


def top_job_roles(
    jobs_df: pd.DataFrame,
    top_n: int = 20,
    source_key: Optional[str] = None,
) -> pd.DataFrame:
    """Most frequently advertised normalized job roles."""
    df = _filter_source(jobs_df, source_key)
    return _ranked_counts(df, "normalized_title", "job_role", top_n)


def jobs_by_country(
    jobs_df: pd.DataFrame,
    top_n: int = 20,
    iso_only: bool = True,
    source_key: Optional[str] = None,
) -> pd.DataFrame:
    """Job-posting distribution by standardized country."""
    df = _filter_source(jobs_df, source_key)
    if not _require_columns(df, ("country",)):
        return pd.DataFrame(columns=["country", "country_iso2", "posting_count", "share_pct"])
    sub = df.loc[df["country_iso2"].notna()] if (iso_only and "country_iso2" in df.columns) else df
    sub = sub.loc[sub["country"].notna()]
    if sub.empty:
        return pd.DataFrame(columns=["country", "country_iso2", "posting_count", "share_pct"])
    total = len(sub)
    if "country_iso2" in sub.columns:
        grp = (
            sub.groupby(["country", "country_iso2"], dropna=False)
            .size()
            .reset_index(name="posting_count")
            .sort_values("posting_count", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
    else:
        grp = _ranked_counts(sub, "country", "country", top_n)
        grp["country_iso2"] = None
        return grp[["country", "country_iso2", "posting_count", "share_pct"]]
    grp["posting_count"] = grp["posting_count"].astype(int)
    grp["share_pct"] = ((grp["posting_count"] / total) * 100).round(2)
    return grp


def employment_type_distribution(
    jobs_df: pd.DataFrame,
    top_n: int = 10,
    source_key: Optional[str] = None,
    include_missing: bool = False,
) -> pd.DataFrame:
    """Employment-type breakdown (Full-time, Part-time, Contract, etc.)."""
    df = _filter_source(jobs_df, source_key)
    return _ranked_counts(
        df,
        "employment_type",
        "employment_type",
        top_n,
        dropna=not include_missing,
    )


def work_model_distribution(
    jobs_df: pd.DataFrame,
    source_key: Optional[str] = None,
    include_missing: bool = False,
) -> pd.DataFrame:
    """Remote, Hybrid, and On-site posting distribution."""
    df = _filter_source(jobs_df, source_key)
    return _ranked_counts(
        df,
        "work_model",
        "work_model",
        top_n=10,
        dropna=not include_missing,
    )


def top_companies(
    jobs_df: pd.DataFrame,
    top_n: int = 20,
    source_key: Optional[str] = None,
) -> pd.DataFrame:
    """Company-wise job-posting counts (excluding null employer names)."""
    df = _filter_source(jobs_df, source_key)
    return _ranked_counts(df, "company_name", "company_name", top_n)


def jobs_by_industry(
    jobs_df: pd.DataFrame,
    top_n: int = 20,
    min_coverage_pct: float = 20.0,
    source_key: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Analyze industry demand with explicit reliability & coverage disclosure."""
    df = _filter_source(jobs_df, source_key)
    if df.empty or "industry" not in df.columns:
        return pd.DataFrame(columns=["industry", "posting_count", "share_pct"]), {
            "non_null_count": 0,
            "total_rows": int(len(df)),
            "coverage_pct": 0.0,
            "reliable": False,
            "warning": "Industry column is missing or empty.",
        }
    non_null = int(df["industry"].notna().sum())
    cov_pct = round((non_null / len(df)) * 100, 2)
    reliable = cov_pct >= min_coverage_pct
    warning = (
        None
        if reliable
        else (
            f"Only {non_null:,} of {len(df):,} postings ({cov_pct:.2f}%) report "
            "industry. Results reflect that narrow subset and are not representative "
            "of the full dataset."
        )
    )
    table = _ranked_counts(df, "industry", "industry", top_n)
    return table, {
        "non_null_count": non_null,
        "total_rows": int(len(df)),
        "coverage_pct": cov_pct,
        "reliable": reliable,
        "warning": warning,
    }
