"""Salary normalization and validation preserving original currency & units.

Never fabricates currency conversions or missing salaries. Records explicit
validation flags for inverted ranges, non-positive values, and unknown units.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# Standard annualization multipliers (clearly flagged via `annualization_assumed`).
ANNUALIZATION_FACTORS: Dict[str, float] = {
    "year": 1.0,
    "month": 12.0,
    "week": 52.0,
    "day": 260.0,
    "hour": 2080.0,
}

_UNIT_MAP: Dict[str, str] = {
    "year": "year",
    "yearly": "year",
    "yr": "year",
    "yrs": "year",
    "annual": "year",
    "annually": "year",
    "per year": "year",
    "per annum": "year",
    "annum": "year",
    "p.a.": "year",
    "pa": "year",
    "month": "month",
    "monthly": "month",
    "mo": "month",
    "per month": "month",
    "week": "week",
    "weekly": "week",
    "wk": "week",
    "per week": "week",
    "day": "day",
    "daily": "day",
    "per day": "day",
    "hour": "hour",
    "hourly": "hour",
    "hr": "hour",
    "hrs": "hour",
    "per hour": "hour",
}

_INVALID_TOKENS = {"", "none", "null", "nan", "n/a", "na", "unknown", "??"}


def normalize_currency(raw_value: object) -> Optional[str]:
    """Normalize currency codes to uppercase ISO-3 where valid; null unknown tokens."""
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return None
    text = str(raw_value).strip().upper()
    if text.lower() in _INVALID_TOKENS:
        return None
    if re.fullmatch(r"[A-Z]{3}", text):
        return text
    return None


def normalize_frequency(raw_value: object) -> Optional[str]:
    """Map raw pay-unit strings to canonical frequencies (`year/month/week/day/hour`)."""
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return None
    token = re.sub(r"\s+", " ", str(raw_value)).strip().lower()
    if token in _INVALID_TOKENS:
        return None
    return _UNIT_MAP.get(token)


def build_salary_records(jobs_df: pd.DataFrame) -> pd.DataFrame:
    """Create validated `salary_records` table from standardized `jobs` DataFrame."""
    has_sal = jobs_df["salary_min_raw"].notna() | jobs_df["salary_max_raw"].notna()
    sub = jobs_df.loc[
        has_sal,
        [
            "job_id",
            "source_key",
            "salary_min_raw",
            "salary_max_raw",
            "salary_currency_raw",
            "salary_frequency_raw",
            "country_iso2",
            "normalized_title",
        ],
    ].copy()

    if sub.empty:
        return pd.DataFrame(
            columns=[
                "job_id",
                "source_key",
                "salary_min_raw",
                "salary_max_raw",
                "currency",
                "frequency_raw",
                "frequency_std",
                "annualized_min",
                "annualized_max",
                "annualization_assumed",
                "is_valid_range",
                "validation_flag",
            ]
        )

    sub["currency"] = sub["salary_currency_raw"].map(normalize_currency)
    sub["frequency_std"] = sub["salary_frequency_raw"].map(normalize_frequency)

    # Validate bounds without destroying raw values
    def _validate_row(row: pd.Series) -> Tuple[int, str]:
        smin = row["salary_min_raw"]
        smax = row["salary_max_raw"]
        if (pd.notna(smin) and smin <= 0) or (pd.notna(smax) and smax <= 0):
            return 0, "non_positive_amount"
        if pd.notna(smin) and pd.notna(smax) and smin > smax:
            return 0, "inverted_range"
        if row["currency"] is None:
            return 0, "missing_currency"
        if row["frequency_std"] is None:
            return 0, "unknown_frequency"
        return 1, "valid"

    flags = sub.apply(_validate_row, axis=1)
    sub["is_valid_range"] = [f[0] for f in flags]
    sub["validation_flag"] = [f[1] for f in flags]

    factors = sub["frequency_std"].map(ANNUALIZATION_FACTORS)
    valid_mask = sub["is_valid_range"] == 1
    sub["annualized_min"] = pd.Series(float("nan"), index=sub.index, dtype="float64")
    sub["annualized_max"] = pd.Series(float("nan"), index=sub.index, dtype="float64")
    min_mask = valid_mask & sub["salary_min_raw"].notna()
    max_mask = valid_mask & sub["salary_max_raw"].notna()
    sub.loc[min_mask, "annualized_min"] = (
        sub.loc[min_mask, "salary_min_raw"] * factors.loc[min_mask]
    ).round(2)
    sub.loc[max_mask, "annualized_max"] = (
        sub.loc[max_mask, "salary_max_raw"] * factors.loc[max_mask]
    ).round(2)

    sub["annualization_assumed"] = (
        valid_mask & (sub["frequency_std"] != "year")
    ).astype(int)

    out_cols = [
        "job_id",
        "source_key",
        "salary_min_raw",
        "salary_max_raw",
        "currency",
        "salary_frequency_raw",
        "frequency_std",
        "annualized_min",
        "annualized_max",
        "annualization_assumed",
        "is_valid_range",
        "validation_flag",
    ]
    result = sub[out_cols].rename(columns={"salary_frequency_raw": "frequency_raw"}).reset_index(drop=True)
    logger.info(
        "Built salary_records: %d total (%d valid, %d flagged)",
        len(result),
        int((result["is_valid_range"] == 1).sum()),
        int((result["is_valid_range"] == 0).sum()),
    )
    return result
