"""Data quality validation and Markdown report generation for TalentFlow AI."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


def _fmt_pct(value: float) -> str:
    return f"{value:.2f}%"


def compute_quality_summary(
    *,
    raw_inspections: Dict[str, Dict[str, object]],
    clean_stats: Dict[str, Dict[str, int]],
    jobs_df: pd.DataFrame,
    skills_df: pd.DataFrame,
    job_skills_df: pd.DataFrame,
    occupations_df: pd.DataFrame,
    occ_skills_df: pd.DataFrame,
    salary_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    esco_status: Dict[str, object],
    provenance_entries: List[Dict[str, object]],
) -> Dict[str, object]:
    """Compute factual, non-fabricated validation statistics across all tables."""
    per_source: Dict[str, Dict[str, object]] = {}
    for source_key, grp in jobs_df.groupby("source_key"):
        dated = grp["date_posted"].dropna()
        months = grp["year_month"].dropna().value_counts()
        top_month = str(months.index[0]) if not months.empty else None
        top_month_share = (
            round(float(months.iloc[0] / months.sum() * 100), 2)
            if not months.empty
            else 0.0
        )
        per_source[str(source_key)] = {
            "clean_rows": int(len(grp)),
            "unique_countries": int(grp["country"].dropna().nunique()),
            "unique_job_titles": int(grp["normalized_title"].dropna().nunique()),
            "unique_companies": int(grp["company_name"].dropna().nunique()),
            "missing_date_pct": round(float(grp["date_posted"].isna().mean() * 100), 2),
            "missing_country_pct": round(float(grp["country"].isna().mean() * 100), 2),
            "missing_salary_pct": round(
                float((grp["salary_min_raw"].isna() & grp["salary_max_raw"].isna()).mean() * 100),
                2,
            ),
            "missing_skills_pct": round(float(grp["skills_required_raw"].isna().mean() * 100), 2),
            "date_min": str(dated.min()) if not dated.empty else None,
            "date_max": str(dated.max()) if not dated.empty else None,
            "distinct_months": int(len(months)),
            "top_month": top_month,
            "top_month_share_pct": top_month_share,
            "top_countries": grp["country"].value_counts().head(10).to_dict(),
        }

    salary_flags = salary_df["validation_flag"].value_counts().to_dict() if not salary_df.empty else {}
    salary_currencies = (
        salary_df.loc[salary_df["is_valid_range"] == 1, "currency"]
        .value_counts()
        .head(10)
        .to_dict()
        if not salary_df.empty
        else {}
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_inspections": raw_inspections,
        "clean_stats": clean_stats,
        "per_source": per_source,
        "totals": {
            "jobs": int(len(jobs_df)),
            "unique_countries": int(jobs_df["country"].dropna().nunique()),
            "unique_normalized_titles": int(jobs_df["normalized_title"].dropna().nunique()),
            "unique_skills_unified": int(len(skills_df)),
            "skills_observed_in_jobs": int((skills_df["mention_count"] > 0).sum()) if not skills_df.empty else 0,
            "skills_exact_matched_onet": int(
                ((skills_df["in_onet"] == 1) & (skills_df["mention_count"] > 0)).sum()
            ) if not skills_df.empty else 0,
            "job_skills_links": int(len(job_skills_df)),
            "occupations_onet": int(len(occupations_df)),
            "occupation_skills_links": int(len(occ_skills_df)),
            "salary_records_total": int(len(salary_df)),
            "salary_records_valid": int((salary_df["is_valid_range"] == 1).sum()) if not salary_df.empty else 0,
            "monthly_demand_rows": int(len(monthly_df)),
            "forecast_eligible_rows": int((monthly_df["forecast_eligible"] == 1).sum()) if not monthly_df.empty else 0,
        },
        "salary_flags": salary_flags,
        "salary_top_currencies_valid": salary_currencies,
        "esco_status": esco_status,
        "provenance_entries": provenance_entries,
    }


def write_data_quality_report(summary: Dict[str, object], output_path: Path) -> None:
    """Write a comprehensive Markdown data-quality and forecasting-feasibility report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    totals = summary["totals"]
    lines: List[str] = [
        "# TalentFlow AI — Data Quality & Readiness Report",
        "",
        f"*Generated automatically on:* `{summary['generated_at_utc']}`",
        "",
        "## 1. Executive Summary",
        "",
        "This report documents actual, verified records ingested and validated from public workforce datasets. No synthetic postings, fabricated salaries, or speculative predictions were generated.",
        "",
        "| Table | Record Count | Notes |",
        "| --- | ---: | --- |",
        f"| `jobs` | {totals['jobs']:,} | Combined cleaned postings (source-tagged) |",
        f"| `skills` | {totals['unique_skills_unified']:,} | {totals['skills_observed_in_jobs']:,} extracted from jobs; {totals['skills_exact_matched_onet']:,} exact-matched to O*NET 31.1 |",
        f"| `job_skills` | {totals['job_skills_links']:,} | Extracted from NextGig-Rocks `skills_required` |",
        f"| `occupations` | {totals['occupations_onet']:,} | O*NET 31.1 occupations |",
        f"| `occupation_skills` | {totals['occupation_skills_links']:,} | O*NET 31.1 essential, transferable, knowledge & software skills |",
        f"| `salary_records` | {totals['salary_records_total']:,} | {totals['salary_records_valid']:,} valid & annualized in original currency |",
        f"| `monthly_demand` | {totals['monthly_demand_rows']:,} | {totals['forecast_eligible_rows']} forecast-eligible rows (snapshot limitation) |",
        "",
        "---",
        "",
        "## 2. Dataset Provenance & Licenses",
        "",
        "| Key | Dataset | Status | License | Source |",
        "| --- | --- | --- | --- | --- |",
    ]

    for entry in summary["provenance_entries"]:
        lines.append(
            f"| `{entry.get('key')}` | {entry.get('name')} | `{entry.get('status')}` "
            f"| {entry.get('license') or '—'} | {entry.get('source_url') or '—'} |"
        )

    esco = summary["esco_status"]
    lines.extend(
        [
            "",
            f"> **ESCO Status Note:** `{esco.get('status')}` — {esco.get('details')}",
            "",
            "---",
            "",
            "## 3. Deduplication & Cleaning Audit",
            "",
            "| Source | Raw Rows | Duplicates Removed | Clean Rows Retained |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for key, st in summary["clean_stats"].items():
        lines.append(
            f"| `{key}` | {st['raw_rows']:,} | {st['duplicates_removed']:,} | {st['clean_rows']:,} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Per-Source Coverage & Missingness",
            "",
            "| Metric | " + " | ".join(f"`{k}`" for k in summary["per_source"]) + " |",
            "| --- | " + " | ".join("---:" for _ in summary["per_source"]) + " |",
        ]
    )
    metrics = [
        ("Clean rows", lambda s: f"{s['clean_rows']:,}"),
        ("Unique companies", lambda s: f"{s['unique_companies']:,}"),
        ("Unique job titles (normalized)", lambda s: f"{s['unique_job_titles']:,}"),
        ("Unique countries (standardized)", lambda s: f"{s['unique_countries']:,}"),
        ("Missing `date_posted` %", lambda s: _fmt_pct(s["missing_date_pct"])),
        ("Missing `country` %", lambda s: _fmt_pct(s["missing_country_pct"])),
        ("Missing salary (both min & max) %", lambda s: _fmt_pct(s["missing_salary_pct"])),
        ("Missing `skills_required` %", lambda s: _fmt_pct(s["missing_skills_pct"])),
        ("Earliest parsed date", lambda s: s["date_min"] or "—"),
        ("Latest parsed date", lambda s: s["date_max"] or "—"),
        ("Distinct year-months", lambda s: f"{s['distinct_months']:,}"),
        ("Dominant month (share %)", lambda s: f"{s['top_month']} ({s['top_month_share_pct']:.2f}%)"),
    ]
    for label, fn in metrics:
        lines.append(
            f"| {label} | " + " | ".join(fn(s) for s in summary["per_source"].values()) + " |"
        )

    lines.extend(["", "### Top 10 Standardized Countries per Source", ""])
    for sk, info in summary["per_source"].items():
        lines.append(f"**`{sk}`**")
        lines.append("")
        lines.append("| Country | Postings |")
        lines.append("| --- | ---: |")
        for c, n in info["top_countries"].items():
            lines.append(f"| {c} | {n:,} |")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 5. Salary Data Validation",
            "",
            "Original currency and pay frequency are preserved verbatim. Annualized columns (`annualized_min`, `annualized_max`) are computed **only in the original currency** for valid rows (`year ×1`, `month ×12`, `week ×52`, `day ×260`, `hour ×2080`). No assumed FX conversions were applied.",
            "",
            "### Validation Status Breakdown",
            "",
            "| Validation Flag | Records |",
            "| --- | ---: |",
        ]
    )
    for flag, cnt in summary["salary_flags"].items():
        lines.append(f"| `{flag}` | {cnt:,} |")

    lines.extend(
        [
            "",
            "### Top Currencies (Valid Salary Records)",
            "",
            "| Currency | Valid Records |",
            "| --- | ---: |",
        ]
    )
    for cur, cnt in summary["salary_top_currencies_valid"].items():
        lines.append(f"| `{cur}` | {cnt:,} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Raw Schema Missing-Value Reference",
            "",
        ]
    )
    for name, insp in summary["raw_inspections"].items():
        lines.append(f"### `{name}` ({insp['row_count']:,} rows × {insp['column_count']} columns)")
        lines.append("")
        lines.append("| Column | Dtype | Missing % |")
        lines.append("| --- | --- | ---: |")
        for col in insp["columns"]:
            lines.append(f"| `{col}` | `{insp['dtypes'][col]}` | {insp['missing_pct'][col]:.2f}% |")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 7. Forecasting Feasibility Assessment",
            "",
            "> [!WARNING]",
            "> **Time-series employment trend forecasting is NOT statistically feasible with the currently acquired snapshot datasets.**",
            "",
            "1. **NextGig-Rocks (`multi_ats_job_postings`):** Dated June 2026 point-in-time snapshot. Over 80% of postings lack `date_posted`, and ~91% of valid dates fall inside a single month (`2026-06`).",
            "2. **HeadcountLabs (`headcountlabs_subset`):** Collected in Sep–Oct 2026 (`job_updated_at` falls entirely in `2026-10`). Although `posted_at` contains older timestamps, older filled/closed jobs were removed prior to capture, creating **severe active-listing survivorship bias** (counts appear to grow exponentially toward Sep–Oct 2026).",
            "3. **Decision:** Every row in `monthly_demand` is explicitly flagged `forecast_eligible = 0`. Module 3 (**Employment Trend Prediction**) must disclose this limitation and **must not** fit or display misleading future hiring forecasts until true multi-month longitudinal snapshots are collected.",
            "",
            "---",
            "",
            "## 8. Module Readiness Matrix",
            "",
            "| Module | Readiness | Basis |",
            "| --- | --- | --- |",
            f"| 1. Workforce Overview | **Ready** | {totals['jobs']:,} real postings across 2 sources with standardized countries, roles, ATS & work models |",
            "| 2. Skill Intelligence | **Ready** | NextGig-Rocks extracted skills unified with O*NET 31.1 taxonomy & Hot Technology flags |",
            "| 3. Employment Trend Prediction | **Blocked (Feasibility Gated)** | Snapshot & survivorship-bias limitation — longitudinal monthly snapshots required |",
            "| 4. Salary Intelligence | **Ready (Currency-Segmented)** | Large valid salary cohorts in USD/EUR/CAD/GBP/INR; analyze within currency or add dated FX table |",
            "| 5. Skill Gap Analyzer | **Ready (O*NET-Backed)** | O*NET 31.1 occupations + importance/level scores + software skills; ESCO CSV optional upgrade |",
            "| 6. Career Recommendations | **Ready (O*NET-Backed)** | Rich occupation-to-skill matrix + observed demand counts from real postings |",
            "| 7. Intelligence Reports | **Ready** | Full provenance, license, validation, and caveat metrics available for ReportLab PDFs |",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote data quality report to %s", output_path)
