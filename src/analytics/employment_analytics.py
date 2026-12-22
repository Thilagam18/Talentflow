"""Posting-volume time-series diagnostics and trend feasibility checks.

Never conflates observed posting counts in a snapshot with real macroeconomic
employment growth, and never invents historical or future observations.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd


def assess_trend_feasibility(
    monthly_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    min_months: int = 12,
) -> Dict[str, object]:
    """Evaluate empirically whether each source supports unbiased trend analysis."""
    results: Dict[str, Dict[str, object]] = {}
    if jobs_df.empty or "source_key" not in jobs_df.columns:
        return {"overall_forecast_feasible": False, "sources": results}

    for source_key, grp in jobs_df.groupby("source_key"):
        total = int(len(grp))
        dated_count = int(grp["date_posted"].notna().sum()) if "date_posted" in grp.columns else 0
        missing_pct = round(((total - dated_count) / total) * 100, 2) if total else 100.0
        months = grp["year_month"].dropna().value_counts() if "year_month" in grp.columns else pd.Series(dtype=int)
        top_month = str(months.index[0]) if not months.empty else None
        top_share = (
            round(float(months.iloc[0] / months.sum() * 100), 2)
            if not months.empty
            else 0.0
        )
        eligible_rows = (
            int(
                monthly_df.loc[
                    monthly_df["source_key"] == source_key, "forecast_eligible"
                ].sum()
            )
            if (not monthly_df.empty and "forecast_eligible" in monthly_df.columns)
            else 0
        )
        snapshot_period = (
            str(grp["snapshot_period"].dropna().iloc[0])
            if ("snapshot_period" in grp.columns and grp["snapshot_period"].notna().any())
            else None
        )
        results[str(source_key)] = {
            "total_postings": total,
            "dated_postings": dated_count,
            "missing_date_pct": missing_pct,
            "distinct_months": int(len(months)),
            "snapshot_period": snapshot_period,
            "dominant_month": top_month,
            "dominant_month_share_pct": top_share,
            "forecast_eligible_rows": eligible_rows,
            "trend_feasible": eligible_rows >= min_months,
            "caveat": (
                "Observed posting counts reflect a point-in-time snapshot, NOT "
                "longitudinal hiring volume or actual employment growth."
            ),
        }

    overall_feasible = any(v["trend_feasible"] for v in results.values())
    return {"overall_forecast_feasible": overall_feasible, "sources": results}


def posting_volume_over_time(
    monthly_df: pd.DataFrame,
    *,
    source_key: Optional[str] = None,
    freq: str = "M",
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Aggregate observed posting counts by month (`M`) or year (`Y`)."""
    if monthly_df.empty or "year_month" not in monthly_df.columns:
        return pd.DataFrame(columns=["period", "source_key", "posting_count"]), {
            "freq": freq,
            "is_trend_valid": False,
            "note": "No dated monthly observations available.",
        }

    df = monthly_df.copy()
    if source_key is not None and "source_key" in df.columns:
        df = df.loc[df["source_key"] == source_key]
    if start_month:
        df = df.loc[df["year_month"] >= start_month]
    if end_month:
        df = df.loc[df["year_month"] <= end_month]
    if df.empty:
        return pd.DataFrame(columns=["period", "source_key", "posting_count"]), {
            "freq": freq,
            "is_trend_valid": False,
            "note": "No observations match the selected filter range.",
        }

    if freq.upper() == "Y":
        df["period"] = df["year_month"].astype(str).str.slice(0, 4)
        out = (
            df.groupby(["source_key", "period"], as_index=False)["posting_count"]
            .sum()
            .sort_values(["source_key", "period"])
            .reset_index(drop=True)
        )
    else:
        out = (
            df.rename(columns={"year_month": "period"})[
                ["source_key", "period", "posting_count", "forecast_eligible"]
            ]
            .sort_values(["source_key", "period"])
            .reset_index(drop=True)
        )

    is_valid = (
        bool((df["forecast_eligible"] == 1).all())
        if "forecast_eligible" in df.columns
        else False
    )
    return out, {
        "freq": freq.upper(),
        "is_trend_valid": is_valid,
        "note": (
            "Snapshot caveat: observed posting counts reflect active listings "
            "at snapshot capture time — NOT actual employment growth."
        ),
    }


def compare_posting_volume_by_dimension(
    jobs_df: pd.DataFrame,
    dimension: str,
    *,
    source_key: str = "headcountlabs_subset",
    top_n: int = 5,
    start_month: str = "2025-01",
    end_month: str = "2026-10",
) -> pd.DataFrame:
    """Compare observed monthly posting counts across top countries or roles."""
    if jobs_df.empty or dimension not in jobs_df.columns or "year_month" not in jobs_df.columns:
        return pd.DataFrame(columns=["period", dimension, "posting_count"])

    sub = jobs_df.loc[
        (jobs_df["source_key"] == source_key)
        & jobs_df["year_month"].notna()
        & jobs_df[dimension].notna()
        & (jobs_df["year_month"] >= start_month)
        & (jobs_df["year_month"] <= end_month)
    ].copy()
    if dimension == "country" and "country_iso2" in sub.columns:
        sub = sub.loc[sub["country_iso2"].notna()]
    if sub.empty:
        return pd.DataFrame(columns=["period", dimension, "posting_count"])

    top_cats = sub[dimension].value_counts().head(top_n).index
    sub = sub.loc[sub[dimension].isin(top_cats)]
    grouped = (
        sub.groupby(["year_month", dimension], as_index=False)
        .size()
        .rename(columns={"year_month": "period", "size": "posting_count"})
        .sort_values(["period", dimension])
        .reset_index(drop=True)
    )
    return grouped


def period_change_diagnostics(
    monthly_df: pd.DataFrame,
    source_key: str = "headcountlabs_subset",
    window_months: int = 6,
) -> pd.DataFrame:
    """Compute descriptive month-over-month deltas strictly flagged as snapshot artifacts."""
    if monthly_df.empty or "year_month" not in monthly_df.columns:
        return pd.DataFrame(columns=["period", "posting_count", "mom_delta", "mom_pct", "direction"])

    sub = (
        monthly_df.loc[monthly_df["source_key"] == source_key]
        .sort_values("year_month")
        .tail(window_months)
        .copy()
    )
    if sub.empty:
        return pd.DataFrame(columns=["period", "posting_count", "mom_delta", "mom_pct", "direction"])
    sub = sub.rename(columns={"year_month": "period"})
    sub["mom_delta"] = sub["posting_count"].diff()
    sub["mom_pct"] = (sub["posting_count"].pct_change() * 100).round(2)
    sub["direction"] = sub["mom_delta"].apply(
        lambda x: "baseline" if pd.isna(x) else ("increase" if x > 0 else ("decrease" if x < 0 else "flat"))
    )
    sub["interpretation_note"] = "Snapshot survivorship-biased posting delta (not employment growth)"
    return sub[["period", "posting_count", "mom_delta", "mom_pct", "direction", "interpretation_note"]].reset_index(drop=True)
