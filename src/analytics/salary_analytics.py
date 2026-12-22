"""Salary intelligence analytics preserving original currencies & pay units.

Rules enforced in code:
- Never mixes different currencies in the same aggregation.
- Uses only validated, annualized figures (`is_valid_range == 1`) with
  transparent disclosure of excluded records.
- Screens extreme unit-mislabeling artifacts (e.g., `$0.01/yr` or `$1.4B/yr`)
  using documented bounds and reports exact excluded counts.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd

# Conservative sanity bounds for annual base compensation to catch unit-labeling
# errors (e.g., annual figures tagged as hourly). Currency-specific where known.
DEFAULT_ANNUAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "USD": (1_000.0, 1_000_000.0),
    "EUR": (1_000.0, 1_000_000.0),
    "GBP": (1_000.0, 1_000_000.0),
    "CAD": (1_000.0, 1_200_000.0),
    "AUD": (1_000.0, 1_200_000.0),
    "INR": (30_000.0, 50_000_000.0),
}


def salary_coverage_summary(
    jobs_df: pd.DataFrame,
    salary_df: pd.DataFrame,
) -> Dict[str, object]:
    """Summarize salary presence, missingness, validation exclusions, and currencies."""
    total_jobs = int(len(jobs_df))
    if salary_df.empty:
        return {
            "total_jobs": total_jobs,
            "jobs_with_salary_fields": 0,
            "coverage_pct": 0.0,
            "missing_salary_pct": 100.0 if total_jobs else 0.0,
            "valid_annualized_records": 0,
            "excluded_records": 0,
            "exclusion_breakdown": {},
            "valid_by_currency": {},
        }

    total_sal = int(len(salary_df))
    valid_mask = salary_df["is_valid_range"] == 1
    valid_count = int(valid_mask.sum())
    excl_df = salary_df.loc[~valid_mask, "validation_flag"].value_counts().to_dict()
    by_cur = (
        salary_df.loc[valid_mask, "currency"].value_counts().head(15).to_dict()
    )
    cov_pct = round((total_sal / total_jobs) * 100, 2) if total_jobs else 0.0
    return {
        "total_jobs": total_jobs,
        "jobs_with_salary_fields": total_sal,
        "coverage_pct": cov_pct,
        "missing_salary_pct": round(100.0 - cov_pct, 2) if total_jobs else 0.0,
        "valid_annualized_records": valid_count,
        "excluded_records": total_sal - valid_count,
        "exclusion_breakdown": {str(k): int(v) for k, v in excl_df.items()},
        "valid_by_currency": {str(k): int(v) for k, v in by_cur.items()},
    }


def filter_salary_cohort(
    salary_df: pd.DataFrame,
    currency: str = "USD",
    *,
    apply_outlier_bounds: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Return a clean single-currency annualized salary DataFrame + audit metadata."""
    cur = currency.upper().strip()
    if salary_df.empty or "currency" not in salary_df.columns:
        return pd.DataFrame(), {
            "currency": cur,
            "period": "annualized",
            "valid_before_outliers": 0,
            "outliers_excluded": 0,
            "final_count": 0,
            "bounds_applied": None,
        }

    sub = salary_df.loc[
        (salary_df["is_valid_range"] == 1) & (salary_df["currency"] == cur)
    ].copy()
    if sub.empty:
        return sub, {
            "currency": cur,
            "period": "annualized",
            "valid_before_outliers": 0,
            "outliers_excluded": 0,
            "final_count": 0,
            "bounds_applied": None,
        }

    sub["annualized_mid"] = sub[["annualized_min", "annualized_max"]].mean(axis=1)
    sub = sub.loc[sub["annualized_mid"].notna()].copy()
    before_outliers = int(len(sub))

    bounds_used: Optional[Tuple[float, float]] = None
    outliers_removed = 0
    if apply_outlier_bounds and before_outliers > 0:
        if cur in DEFAULT_ANNUAL_BOUNDS:
            lo, hi = DEFAULT_ANNUAL_BOUNDS[cur]
            bounds_used = (lo, hi)
            keep = (sub["annualized_mid"] >= lo) & (sub["annualized_mid"] <= hi)
            outliers_removed = int((~keep).sum())
            sub = sub.loc[keep].copy()
        elif before_outliers >= 100:
            lo = float(sub["annualized_mid"].quantile(0.01))
            hi = float(sub["annualized_mid"].quantile(0.99))
            bounds_used = (round(lo, 2), round(hi, 2))
            keep = (sub["annualized_mid"] >= lo) & (sub["annualized_mid"] <= hi)
            outliers_removed = int((~keep).sum())
            sub = sub.loc[keep].copy()

    return sub, {
        "currency": cur,
        "period": "annualized (original currency)",
        "valid_before_outliers": before_outliers,
        "outliers_excluded": outliers_removed,
        "final_count": int(len(sub)),
        "bounds_applied": bounds_used,
    }


def salary_distribution(
    salary_df: pd.DataFrame,
    currency: str = "USD",
    apply_outlier_bounds: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Compute distribution summary statistics strictly within one currency."""
    cohort, meta = filter_salary_cohort(
        salary_df, currency=currency, apply_outlier_bounds=apply_outlier_bounds
    )
    if cohort.empty:
        return pd.DataFrame(), {**meta, "stats": None}

    mid = cohort["annualized_mid"]
    q = mid.quantile([0.10, 0.25, 0.50, 0.75, 0.90])
    stats = {
        "sample_size": int(len(mid)),
        "min": round(float(mid.min()), 2),
        "p10": round(float(q.loc[0.10]), 2),
        "p25": round(float(q.loc[0.25]), 2),
        "median": round(float(q.loc[0.50]), 2),
        "p75": round(float(q.loc[0.75]), 2),
        "p90": round(float(q.loc[0.90]), 2),
        "max": round(float(mid.max()), 2),
        "mean": round(float(mid.mean()), 2),
        "iqr": round(float(q.loc[0.75] - q.loc[0.25]), 2),
    }
    freq_counts = (
        cohort["frequency_std"].value_counts().to_dict()
        if "frequency_std" in cohort.columns
        else {}
    )
    return cohort, {**meta, "stats": stats, "source_frequency_mix": freq_counts}


def _aggregate_salary_by_group(
    merged: pd.DataFrame,
    group_col: str,
    currency: str,
    min_sample_size: int,
    top_n: int,
    sort_by: str = "median_annual",
) -> pd.DataFrame:
    if merged.empty or group_col not in merged.columns:
        return pd.DataFrame(
            columns=[
                group_col,
                "currency",
                "sample_size",
                "p25_annual",
                "median_annual",
                "p75_annual",
                "mean_annual",
                "min_annual",
                "max_annual",
            ]
        )
    grp = merged.groupby(group_col)["annualized_mid"]
    grouped = grp.agg(
        sample_size="count",
        median_annual="median",
        mean_annual="mean",
        min_annual="min",
        max_annual="max",
    )
    grouped = grouped.loc[grouped["sample_size"] >= min_sample_size].copy()
    if grouped.empty:
        return pd.DataFrame(
            columns=[
                group_col,
                "currency",
                "sample_size",
                "p25_annual",
                "median_annual",
                "p75_annual",
                "mean_annual",
                "min_annual",
                "max_annual",
            ]
        )
    valid_groups = merged.loc[merged[group_col].isin(grouped.index)]
    vgrp = valid_groups.groupby(group_col)["annualized_mid"]
    grouped["p25_annual"] = vgrp.quantile(0.25)
    grouped["p75_annual"] = vgrp.quantile(0.75)
    grouped = grouped.reset_index()
    for col in ("p25_annual", "median_annual", "p75_annual", "mean_annual", "min_annual", "max_annual"):
        grouped[col] = grouped[col].round(2)
    grouped["currency"] = currency.upper()
    grouped = grouped.sort_values(sort_by, ascending=False).head(top_n).reset_index(drop=True)
    return grouped[
        [
            group_col,
            "currency",
            "sample_size",
            "p25_annual",
            "median_annual",
            "p75_annual",
            "mean_annual",
            "min_annual",
            "max_annual",
        ]
    ]


def salary_by_job_role(
    jobs_df: pd.DataFrame,
    salary_df: pd.DataFrame,
    currency: str = "USD",
    min_sample_size: int = 30,
    top_n: int = 20,
    sort_by: str = "sample_size",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Salary ranges by normalized job role within a single currency."""
    cohort, meta = filter_salary_cohort(salary_df, currency=currency)
    if cohort.empty or jobs_df.empty or "normalized_title" not in jobs_df.columns:
        return pd.DataFrame(), meta
    merged = cohort.merge(
        jobs_df[["job_id", "normalized_title"]].dropna(), on="job_id", how="inner"
    )
    table = _aggregate_salary_by_group(
        merged, "normalized_title", currency, min_sample_size, top_n, sort_by=sort_by
    )
    return table.rename(columns={"normalized_title": "job_role"}), meta


def salary_by_country(
    jobs_df: pd.DataFrame,
    salary_df: pd.DataFrame,
    currency: str = "USD",
    min_sample_size: int = 30,
    top_n: int = 15,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Salary comparison by country strictly within a single currency."""
    cohort, meta = filter_salary_cohort(salary_df, currency=currency)
    if cohort.empty or jobs_df.empty or "country" not in jobs_df.columns:
        return pd.DataFrame(), meta
    jobs_geo = jobs_df[["job_id", "country", "country_iso2"]].dropna(subset=["country"])
    if "country_iso2" in jobs_geo.columns:
        jobs_geo = jobs_geo.loc[jobs_geo["country_iso2"].notna()]
    merged = cohort.merge(jobs_geo[["job_id", "country"]], on="job_id", how="inner")
    table = _aggregate_salary_by_group(
        merged, "country", currency, min_sample_size, top_n, sort_by="sample_size"
    )
    return table, meta


def salary_by_skill(
    jobs_df: pd.DataFrame,
    job_skills_df: pd.DataFrame,
    skills_df: pd.DataFrame,
    salary_df: pd.DataFrame,
    currency: str = "USD",
    min_sample_size: int = 30,
    top_n: int = 20,
    sort_by: str = "median_annual",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Annualized salary patterns associated with specific skills (single currency)."""
    cohort, meta = filter_salary_cohort(salary_df, currency=currency)
    if cohort.empty or job_skills_df.empty or skills_df.empty:
        return pd.DataFrame(), meta
    merged = (
        cohort[["job_id", "annualized_mid"]]
        .merge(job_skills_df[["job_id", "skill_id"]], on="job_id", how="inner")
        .merge(skills_df[["skill_id", "skill_name"]], on="skill_id", how="inner")
    )
    table = _aggregate_salary_by_group(
        merged, "skill_name", currency, min_sample_size, top_n, sort_by=sort_by
    )
    return table, meta


def extreme_salary_roles(
    jobs_df: pd.DataFrame,
    salary_df: pd.DataFrame,
    currency: str = "USD",
    min_sample_size: int = 30,
    top_n: int = 10,
) -> Dict[str, object]:
    """Identify highest- and lowest-paying job roles with sufficient sample size."""
    cohort, meta = filter_salary_cohort(salary_df, currency=currency)
    if cohort.empty or jobs_df.empty or "normalized_title" not in jobs_df.columns:
        return {"highest": pd.DataFrame(), "lowest": pd.DataFrame(), "meta": meta}
    merged = cohort.merge(
        jobs_df[["job_id", "normalized_title"]].dropna(), on="job_id", how="inner"
    )
    all_roles = _aggregate_salary_by_group(
        merged,
        "normalized_title",
        currency,
        min_sample_size=min_sample_size,
        top_n=10_000,
        sort_by="median_annual",
    ).rename(columns={"normalized_title": "job_role"})
    if all_roles.empty:
        return {"highest": all_roles, "lowest": all_roles, "meta": meta}
    return {
        "highest": all_roles.head(top_n).reset_index(drop=True),
        "lowest": all_roles.sort_values("median_annual", ascending=True)
        .head(top_n)
        .reset_index(drop=True),
        "meta": meta,
    }
