"""Validation and edge-case tests for TalentFlow AI analytics & Plotly charts."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.analytics import (  # noqa: E402
    chart_builder,
    employment_analytics,
    salary_analytics,
    skill_analytics,
    workforce_analytics,
)

PROC = config.PROCESSED_DATA_DIR


@pytest.fixture(scope="module")
def data_bundle() -> dict[str, pd.DataFrame]:
    required = [
        "jobs",
        "skills",
        "job_skills",
        "occupations",
        "occupation_skills",
        "salary_records",
        "monthly_demand",
    ]
    missing = [name for name in required if not (PROC / f"{name}.parquet").exists()]
    if missing:
        pytest.skip(f"Processed parquet files missing: {missing}")
    return {name: pd.read_parquet(PROC / f"{name}.parquet") for name in required}


def test_empty_and_missing_column_safety() -> None:
    empty = pd.DataFrame()
    kpis = workforce_analytics.compute_workforce_kpis(empty)
    assert kpis["total_postings"] == 0
    assert workforce_analytics.top_job_roles(empty).empty
    assert workforce_analytics.jobs_by_country(empty).empty
    ind_df, ind_meta = workforce_analytics.jobs_by_industry(empty)
    assert ind_df.empty and ind_meta["reliable"] is False

    assert skill_analytics.top_demanded_skills(empty, empty, empty).empty
    assert skill_analytics.skills_by_job_role(empty, empty, empty).empty
    assert skill_analytics.skill_cooccurrence(empty, empty).empty
    assert skill_analytics.check_emerging_skills_feasibility(empty, empty)["feasible"] is False

    sal_cov = salary_analytics.salary_coverage_summary(empty, empty)
    assert sal_cov["valid_annualized_records"] == 0
    dist_df, dist_meta = salary_analytics.salary_distribution(empty, "USD")
    assert dist_df.empty and dist_meta["stats"] is None

    vol_df, vol_meta = employment_analytics.posting_volume_over_time(empty)
    assert vol_df.empty and vol_meta["is_trend_valid"] is False

    # Missing-column robustness
    partial = pd.DataFrame({"title": ["Engineer"]})
    assert workforce_analytics.top_companies(partial).empty
    assert workforce_analytics.work_model_distribution(partial).empty

    # Empty charts return valid Figure objects with annotation
    fig = chart_builder.build_horizontal_ranking_chart(empty, "a", "b", "Empty Test")
    assert isinstance(fig, go.Figure)
    assert len(fig.layout.annotations) == 1


def test_workforce_analytics_real_data(data_bundle: dict[str, pd.DataFrame]) -> None:
    jobs = data_bundle["jobs"]
    kpis = workforce_analytics.compute_workforce_kpis(jobs)
    assert kpis["total_postings"] == len(jobs)
    assert kpis["unique_companies"] > 10_000
    assert kpis["unique_countries_iso2"] >= 50

    roles = workforce_analytics.top_job_roles(jobs, top_n=15)
    assert len(roles) == 15
    assert roles["posting_count"].is_monotonic_decreasing

    countries = workforce_analytics.jobs_by_country(jobs, top_n=15, iso_only=True)
    assert countries.iloc[0]["country"] == "United States"

    wm = workforce_analytics.work_model_distribution(jobs)
    assert set(wm["work_model"]).issubset({"On-site", "Hybrid", "Remote"})

    ind_df, ind_meta = workforce_analytics.jobs_by_industry(jobs)
    assert ind_meta["reliable"] is False
    assert ind_meta["coverage_pct"] < 5.0
    assert ind_meta["warning"] is not None
    assert not ind_df.empty


def test_skill_analytics_and_emerging_gate(data_bundle: dict[str, pd.DataFrame]) -> None:
    jobs = data_bundle["jobs"]
    skills = data_bundle["skills"]
    js = data_bundle["job_skills"]
    occs = data_bundle["occupations"]
    occ_skills = data_bundle["occupation_skills"]

    top20 = skill_analytics.top_demanded_skills(skills, js, jobs, top_n=20)
    assert len(top20) == 20
    assert (top20["share_of_annotated_jobs_pct"] > 0).all()
    assert (top20["share_of_annotated_jobs_pct"] <= 100).all()

    tech = skill_analytics.top_demanded_skills(skills, js, jobs, top_n=15, skill_type="technical")
    assert not tech.empty and (tech["skill_type"] == "technical").all()

    nontech = skill_analytics.top_demanded_skills(skills, js, jobs, top_n=15, skill_type="non_technical")
    assert not nontech.empty and (nontech["skill_type"] == "non_technical").all()

    role_mat = skill_analytics.skills_by_job_role(jobs, js, skills, top_roles=8, top_skills=10)
    assert role_mat.shape == (8, 10)

    country_mat = skill_analytics.skills_by_country(jobs, js, skills, top_countries=6, top_skills=10)
    assert country_mat.shape == (6, 10)

    pairs = skill_analytics.skill_cooccurrence(js, skills, top_skills_pool=25, top_pairs=15)
    assert len(pairs) == 15
    assert pairs["cooccurrence_count"].is_monotonic_decreasing

    occ_dist = skill_analytics.occupation_skill_distribution(occs, occ_skills, top_n=10)
    assert not occ_dist["top_hot_tools"].empty

    emerging = skill_analytics.check_emerging_skills_feasibility(jobs, js)
    assert emerging["feasible"] is False


def test_salary_analytics_currency_and_bounds(data_bundle: dict[str, pd.DataFrame]) -> None:
    jobs = data_bundle["jobs"]
    js = data_bundle["job_skills"]
    skills = data_bundle["skills"]
    sal = data_bundle["salary_records"]

    cov = salary_analytics.salary_coverage_summary(jobs, sal)
    assert cov["valid_annualized_records"] + cov["excluded_records"] == cov["jobs_with_salary_fields"]

    cohort, meta = salary_analytics.salary_distribution(sal, currency="USD", apply_outlier_bounds=True)
    assert not cohort.empty
    assert (cohort["currency"] == "USD").all()
    assert cohort["annualized_mid"].min() >= 1_000.0
    assert cohort["annualized_mid"].max() <= 1_000_000.0
    assert meta["outliers_excluded"] > 0
    assert meta["stats"]["p25"] <= meta["stats"]["median"] <= meta["stats"]["p75"]

    roles, _ = salary_analytics.salary_by_job_role(jobs, sal, currency="USD", min_sample_size=30, top_n=15)
    assert not roles.empty
    assert (roles["sample_size"] >= 30).all()
    assert (roles["currency"] == "USD").all()

    countries, _ = salary_analytics.salary_by_country(jobs, sal, currency="USD", min_sample_size=30, top_n=10)
    assert not countries.empty
    assert (countries["currency"] == "USD").all()

    by_skill, _ = salary_analytics.salary_by_skill(jobs, js, skills, sal, currency="USD", min_sample_size=30, top_n=15)
    assert not by_skill.empty
    assert (by_skill["sample_size"] >= 30).all()

    extremes = salary_analytics.extreme_salary_roles(jobs, sal, currency="USD", min_sample_size=50, top_n=5)
    assert extremes["highest"]["median_annual"].iloc[0] >= extremes["lowest"]["median_annual"].iloc[0]


def test_employment_trends_and_chart_consistency(data_bundle: dict[str, pd.DataFrame]) -> None:
    jobs = data_bundle["jobs"]
    skills = data_bundle["skills"]
    js = data_bundle["job_skills"]
    sal = data_bundle["salary_records"]
    monthly = data_bundle["monthly_demand"]

    feas = employment_analytics.assess_trend_feasibility(monthly, jobs)
    assert feas["overall_forecast_feasible"] is False

    vol, meta = employment_analytics.posting_volume_over_time(monthly, source_key="headcountlabs_subset", freq="M")
    assert not vol.empty and meta["is_trend_valid"] is False

    # Verify Plotly trace data matches underlying calculated DataFrame values exactly
    countries = workforce_analytics.jobs_by_country(jobs, top_n=10, iso_only=True)
    fig_rank = chart_builder.build_horizontal_ranking_chart(
        countries, "country", "posting_count", "Top Countries"
    )
    assert list(fig_rank.data[0].x) == list(countries.sort_values("posting_count", ascending=True)["posting_count"])

    fig_map = chart_builder.build_choropleth_map(countries, "country", "posting_count", "Global Map")
    assert isinstance(fig_map, go.Figure) and len(fig_map.data) == 1

    top20 = skill_analytics.top_demanded_skills(skills, js, jobs, top_n=20)
    fig_skills = chart_builder.build_horizontal_ranking_chart(
        top20, "skill_name", "mention_count", "Top 20 Skills"
    )
    assert sum(fig_skills.data[0].x) == int(top20["mention_count"].sum())

    wm = workforce_analytics.work_model_distribution(jobs)
    fig_donut = chart_builder.build_donut_chart(wm, "work_model", "posting_count", "Work Models")
    assert list(fig_donut.data[0].values) == list(wm["posting_count"])

    role_mat = skill_analytics.skills_by_job_role(jobs, js, skills, top_roles=6, top_skills=8)
    fig_heat = chart_builder.build_heatmap(role_mat, "Role x Skill Heatmap")
    assert fig_heat.data[0].z.shape == role_mat.shape

    roles_sal, _ = salary_analytics.salary_by_job_role(jobs, sal, currency="USD", min_sample_size=50, top_n=10)
    fig_sal = chart_builder.build_salary_range_chart(roles_sal, "job_role", "USD", "USD Salary Ranges")
    assert isinstance(fig_sal, go.Figure)

    cohort, _ = salary_analytics.salary_distribution(sal, currency="USD")
    fig_hist = chart_builder.build_salary_histogram(cohort, "USD", "USD Distribution")
    assert isinstance(fig_hist, go.Figure)

    pairs = skill_analytics.skill_cooccurrence(js, skills, top_skills_pool=20, top_pairs=10)
    fig_co = chart_builder.build_cooccurrence_chart(pairs, "Co-occurrence")
    assert list(fig_co.data[0].x) == list(pairs.sort_values("cooccurrence_count", ascending=True)["cooccurrence_count"])
