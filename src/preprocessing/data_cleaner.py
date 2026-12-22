"""Job posting cleaning, standardization, and conservative deduplication."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Dict, Tuple

import pandas as pd

from src.preprocessing.location_processor import standardize_city, standardize_country

logger = logging.getLogger(__name__)

_WORK_MODEL_MAP: Dict[str, str] = {
    "remote": "Remote",
    "hybrid": "Hybrid",
    "on-site": "On-site",
    "onsite": "On-site",
    "on_site": "On-site",
    "in_person": "On-site",
    "in-person": "On-site",
    "in person": "On-site",
}

_EMP_TYPE_MAP: Dict[str, str] = {
    "full-time": "Full-time",
    "full time": "Full-time",
    "fulltime": "Full-time",
    "full_time": "Full-time",
    "regular": "Full-time",
    "part-time": "Part-time",
    "part time": "Part-time",
    "parttime": "Part-time",
    "part_time": "Part-time",
    "contract": "Contract",
    "contractor": "Contract",
    "freelance": "Contract",
    "temporary": "Temporary",
    "temp": "Temporary",
    "intern": "Internship",
    "internship": "Internship",
}


def normalize_title(raw_value: object) -> str:
    """Standardize whitespace and hyphens in a job title without losing meaning."""
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return ""
    text = str(raw_value).replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", text).strip()


def normalize_work_model(raw_value: object) -> str | None:
    """Standardize work arrangement strings; map invalid tokens to None."""
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return None
    text = str(raw_value).replace("\u2011", "-").replace("\u2013", "-").strip().lower()
    if text in {"", "none", "null", "nan", "??", "unknown", "n/a"}:
        return None
    return _WORK_MODEL_MAP.get(text)


def normalize_employment_type(raw_value: object) -> str | None:
    """Standardize employment type strings; keep pipe-delimited values cleanly formatted."""
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return None
    text = re.sub(r"\s+", " ", str(raw_value)).strip()
    low = text.lower()
    if low in {"", "none", "null", "nan", "other", "unknown", "n/a", "??"}:
        return None
    if low in _EMP_TYPE_MAP:
        return _EMP_TYPE_MAP[low]
    if "|" in text:
        parts = []
        for p in text.split("|"):
            pl = p.strip().lower()
            mapped = _EMP_TYPE_MAP.get(pl, p.strip().title())
            if mapped and mapped not in parts:
                parts.append(mapped)
        return "|".join(parts) if parts else None
    return text.title() if text.isupper() else text


def _stable_id(prefix: str, *parts: object) -> str:
    joined = "|".join("" if p is None else str(p) for p in parts)
    return f"{prefix}_{hashlib.sha1(joined.encode('utf-8')).hexdigest()[:16]}"


def clean_nextgig_jobs(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Standardize NextGig-Rocks postings and remove conservative duplicates."""
    raw_count = len(df)
    out = pd.DataFrame()
    out["source_key"] = ["multi_ats_job_postings"] * raw_count
    out["title_raw"] = df["title"]
    out["title"] = df["title"].map(normalize_title)
    out["normalized_title"] = df["normalized_title"].map(normalize_title)
    out["company_name"] = df["company_name"].fillna("").astype(str).str.strip().replace("", None)
    out["ats_name"] = df["ats_name"].astype("object").where(df["ats_name"].notna(), None)
    out["industry"] = df["industry"].astype("object").where(df["industry"].notna(), None)
    out["employment_type"] = df["employment_type"].map(normalize_employment_type)
    out["work_model"] = df["work_model"].map(normalize_work_model)
    out["experience_level"] = df["job_level_normalized"].fillna(df["experience_level"]).astype("object")
    out.loc[out["experience_level"].isna(), "experience_level"] = None
    out["education_level"] = df["education_level"].astype("object").where(df["education_level"].notna(), None)

    countries = df["country"].map(standardize_country)
    out["country_raw"] = df["country"].astype("object").where(df["country"].notna(), None)
    out["country_iso2"] = [c[0] for c in countries]
    out["country"] = [c[1] for c in countries]
    out["city"] = df["city"].map(standardize_city)
    out["location_resolved"] = df["location_resolved"].astype("object").where(df["location_resolved"].notna(), None)
    out["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    parsed_dates = pd.to_datetime(df["date_posted"], errors="coerce", utc=True)
    out["date_posted"] = parsed_dates.dt.strftime("%Y-%m-%d").where(parsed_dates.notna(), None)
    out["year_month"] = parsed_dates.dt.strftime("%Y-%m").where(parsed_dates.notna(), None)
    out["snapshot_period"] = "2026-06"

    out["salary_min_raw"] = pd.to_numeric(df["salary_min"], errors="coerce")
    out["salary_max_raw"] = pd.to_numeric(df["salary_max"], errors="coerce")
    out["salary_currency_raw"] = df["salary_currency"].astype("object").where(df["salary_currency"].notna(), None)
    out["salary_frequency_raw"] = df["salary_rate_unit"].astype("object").where(df["salary_rate_unit"].notna(), None)
    out["skills_required_raw"] = df["skills_required"].astype("object").where(df["skills_required"].notna(), None)
    out["job_description"] = df["job_description"].astype("object").where(df["job_description"].notna(), None)

    # Conservative deduplication: identical normalized title + company + resolved location
    # + ATS + date_posted + salary bounds (preserves genuinely distinct requisitions)
    dedup_subset = [
        "normalized_title",
        "company_name",
        "location_resolved",
        "ats_name",
        "date_posted",
        "salary_min_raw",
        "salary_max_raw",
    ]
    before_dedup = len(out)
    out = out.drop_duplicates(subset=dedup_subset, keep="first").reset_index(drop=True)
    dups_removed = before_dedup - len(out)

    # Deterministic IDs after deduplication
    out["job_id"] = [
        _stable_id("ng", idx, row.title, row.company_name, row.location_resolved)
        for idx, row in enumerate(out.itertuples(index=False))
    ]
    logger.info(
        "Cleaned NextGig-Rocks: %d raw -> %d kept (%d conservative duplicates removed)",
        raw_count,
        len(out),
        dups_removed,
    )
    return out, {
        "raw_rows": raw_count,
        "duplicates_removed": dups_removed,
        "clean_rows": len(out),
    }


def clean_headcountlabs_jobs(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Standardize HeadcountLabs tech-jobs snapshot; deduplicate strictly on `job_id`."""
    raw_count = len(df)
    out = pd.DataFrame()
    out["job_id"] = "hcl_" + df["job_id"].astype(str)
    out["source_key"] = ["headcountlabs_subset"] * raw_count
    out["title_raw"] = df["title"]
    out["title"] = df["title"].map(normalize_title)
    out["normalized_title"] = out["title"].str.lower()
    out["company_name"] = df["employer_name"].astype("object").where(df["employer_name"].notna(), None)
    out["ats_name"] = df["source_type"].astype("object").where(df["source_type"].notna(), None)
    out["industry"] = None
    out["employment_type"] = df["employment_type"].map(normalize_employment_type)
    out["work_model"] = df["work_arrangement"].map(normalize_work_model)
    out["experience_level"] = None
    out["education_level"] = None

    countries = df["location_country"].map(standardize_country)
    out["country_raw"] = df["location_country"].astype("object").where(df["location_country"].notna(), None)
    out["country_iso2"] = [c[0] for c in countries]
    out["country"] = [c[1] for c in countries]
    out["city"] = df["location_city"].map(standardize_city)
    out["location_resolved"] = df["location_region"].astype("object").where(df["location_region"].notna(), None)
    out["latitude"] = None
    out["longitude"] = None

    parsed_dates = pd.to_datetime(df["posted_at"], errors="coerce", utc=True)
    out["date_posted"] = parsed_dates.dt.strftime("%Y-%m-%d").where(parsed_dates.notna(), None)
    out["year_month"] = parsed_dates.dt.strftime("%Y-%m").where(parsed_dates.notna(), None)
    out["snapshot_period"] = "2026-10"

    out["salary_min_raw"] = pd.to_numeric(df["pay_min"], errors="coerce")
    out["salary_max_raw"] = pd.to_numeric(df["pay_max"], errors="coerce")
    out["salary_currency_raw"] = df["pay_currency"].astype("object").where(df["pay_currency"].notna(), None)
    out["salary_frequency_raw"] = df["pay_interval"].astype("object").where(df["pay_interval"].notna(), None)
    out["skills_required_raw"] = None
    out["job_description"] = None

    before_dedup = len(out)
    out = out.drop_duplicates(subset=["job_id"], keep="first").reset_index(drop=True)
    dups_removed = before_dedup - len(out)

    logger.info(
        "Cleaned HeadcountLabs: %d raw -> %d kept (%d duplicate job_id removed)",
        raw_count,
        len(out),
        dups_removed,
    )
    return out, {
        "raw_rows": raw_count,
        "duplicates_removed": dups_removed,
        "clean_rows": len(out),
    }


def build_monthly_demand(jobs_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly posting counts and explicitly flag forecasting eligibility.

    Neither single-point-in-time snapshot supports unbiased time-series forecasting:
    - NextGig-Rocks is ~80.65% missing dates and heavily concentrated in 2026-06.
    - HeadcountLabs reflects only active/surviving listings collected in Sep-Oct 2026,
      exhibiting severe survivorship bias for earlier `posted_at` months.
    """
    dated = jobs_df.loc[jobs_df["year_month"].notna(), ["source_key", "year_month"]].copy()
    if dated.empty:
        return pd.DataFrame(
            columns=[
                "source_key",
                "year_month",
                "posting_count",
                "share_of_source_dated_pct",
                "is_snapshot_period",
                "forecast_eligible",
                "ineligibility_reason",
            ]
        )

    agg = (
        dated.groupby(["source_key", "year_month"], as_index=False)
        .size()
        .rename(columns={"size": "posting_count"})
    )
    totals = agg.groupby("source_key")["posting_count"].transform("sum")
    agg["share_of_source_dated_pct"] = ((agg["posting_count"] / totals) * 100).round(3)

    reasons = {
        "multi_ats_job_postings": (
            "Single-month snapshot (2026-06); ~80% missing date_posted; "
            "not valid for historical trend forecasting."
        ),
        "headcountlabs_subset": (
            "Active-listing snapshot (Sep-Oct 2026); earlier posted_at months "
            "suffer severe survivorship bias because closed jobs were removed."
        ),
    }
    snapshot_map = {
        "multi_ats_job_postings": "2026-06",
        "headcountlabs_subset": "2026-10",
    }
    agg["is_snapshot_period"] = [
        1 if ym == snapshot_map.get(sk) else 0
        for sk, ym in zip(agg["source_key"], agg["year_month"])
    ]
    agg["forecast_eligible"] = 0
    agg["ineligibility_reason"] = agg["source_key"].map(
        lambda sk: reasons.get(sk, "Single snapshot; insufficient longitudinal history.")
    )
    return agg.sort_values(["source_key", "year_month"]).reset_index(drop=True)
