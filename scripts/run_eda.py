"""Reproducible EDA runner exporting factual analytics summaries to JSON.

Usage (Windows PowerShell):
    .venv\\Scripts\\python.exe scripts\\run_eda.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.analytics import (  # noqa: E402
    employment_analytics,
    salary_analytics,
    skill_analytics,
    workforce_analytics,
)


def main() -> None:
    proc = config.PROCESSED_DATA_DIR
    jobs = pd.read_parquet(proc / "jobs.parquet")
    skills = pd.read_parquet(proc / "skills.parquet")
    job_skills = pd.read_parquet(proc / "job_skills.parquet")
    occupations = pd.read_parquet(proc / "occupations.parquet")
    occ_skills = pd.read_parquet(proc / "occupation_skills.parquet")
    salary = pd.read_parquet(proc / "salary_records.parquet")
    monthly = pd.read_parquet(proc / "monthly_demand.parquet")

    _, ind_meta = workforce_analytics.jobs_by_industry(jobs)
    _, usd_meta = salary_analytics.salary_distribution(salary, currency="USD")
    _, eur_meta = salary_analytics.salary_distribution(salary, currency="EUR")
    _, inr_meta = salary_analytics.salary_distribution(salary, currency="INR")
    usd_extremes = salary_analytics.extreme_salary_roles(
        jobs, salary, currency="USD", min_sample_size=50, top_n=5
    )
    usd_skills, _ = salary_analytics.salary_by_skill(
        jobs, job_skills, skills, salary, currency="USD", min_sample_size=50, top_n=10
    )
    occ_dist = skill_analytics.occupation_skill_distribution(occupations, occ_skills, top_n=10)

    summary = {
        "workforce_kpis": workforce_analytics.compute_workforce_kpis(jobs),
        "top_10_roles": workforce_analytics.top_job_roles(jobs, top_n=10).to_dict(orient="records"),
        "top_10_countries_iso": workforce_analytics.jobs_by_country(jobs, top_n=10).to_dict(orient="records"),
        "work_models": workforce_analytics.work_model_distribution(jobs).to_dict(orient="records"),
        "employment_types": workforce_analytics.employment_type_distribution(jobs, top_n=8).to_dict(orient="records"),
        "top_10_companies": workforce_analytics.top_companies(jobs, top_n=10).to_dict(orient="records"),
        "industry_coverage": ind_meta,
        "top_20_skills": skill_analytics.top_demanded_skills(skills, job_skills, jobs, top_n=20).to_dict(orient="records"),
        "top_10_technical_skills": skill_analytics.top_demanded_skills(
            skills, job_skills, jobs, top_n=10, skill_type="technical"
        ).to_dict(orient="records"),
        "top_10_non_technical_skills": skill_analytics.top_demanded_skills(
            skills, job_skills, jobs, top_n=10, skill_type="non_technical"
        ).to_dict(orient="records"),
        "top_10_skill_pairs": skill_analytics.skill_cooccurrence(
            job_skills, skills, top_skills_pool=30, top_pairs=10
        ).to_dict(orient="records"),
        "top_10_onet_hot_tools": occ_dist["top_hot_tools"].to_dict(orient="records"),
        "emerging_skills_feasibility": skill_analytics.check_emerging_skills_feasibility(jobs, job_skills),
        "salary_coverage": salary_analytics.salary_coverage_summary(jobs, salary),
        "salary_distributions": {
            "USD": usd_meta,
            "EUR": eur_meta,
            "INR": inr_meta,
        },
        "usd_highest_roles_n50": usd_extremes["highest"].to_dict(orient="records"),
        "usd_lowest_roles_n50": usd_extremes["lowest"].to_dict(orient="records"),
        "usd_top_skills_by_median_n50": usd_skills.to_dict(orient="records"),
        "trend_feasibility": employment_analytics.assess_trend_feasibility(monthly, jobs),
    }

    out_path = config.BASE_DIR / "reports" / "eda_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved EDA summary to {out_path}")
    print(json.dumps({
        "kpis": summary["workforce_kpis"],
        "work_models": summary["work_models"],
        "top_5_roles": summary["top_10_roles"][:5],
        "top_5_countries": summary["top_10_countries_iso"][:5],
        "top_5_companies": summary["top_10_companies"][:5],
        "top_5_tech_skills": summary["top_10_technical_skills"][:5],
        "top_5_nontech_skills": summary["top_10_non_technical_skills"][:5],
        "top_5_pairs": summary["top_10_skill_pairs"][:5],
        "top_5_hot_tools": summary["top_10_onet_hot_tools"][:5],
        "usd_stats": usd_meta["stats"],
        "usd_outliers_excluded": usd_meta["outliers_excluded"],
        "eur_stats": eur_meta["stats"],
        "inr_stats": inr_meta["stats"],
        "usd_highest": summary["usd_highest_roles_n50"][:3],
        "usd_lowest": summary["usd_lowest_roles_n50"][:3],
        "usd_top_skills": summary["usd_top_skills_by_median_n50"][:5],
        "emerging_feasible": summary["emerging_skills_feasibility"]["feasible"],
        "trend_feasible": summary["trend_feasibility"]["overall_forecast_feasible"],
    }, indent=2))


if __name__ == "__main__":
    main()
