"""Module 4: Salary Intelligence & Validated USD Salary Estimator."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics import chart_builder, salary_analytics
from src.models import model_evaluation
from src.ui.components import render_empty_state, render_kpi_row, render_page_header
from src.ui.data_service import (
    load_job_skills,
    load_jobs,
    load_json_report,
    load_salary_model_bundle,
    load_salary_records,
    load_skills,
)

render_page_header(
    eyebrow="Module 04 · Intelligence",
    title="Salary Intelligence",
    subtitle=(
        "Single-currency annualized compensation distributions, role/country/skill "
        "comparisons, validation exclusions, and ML-backed USD salary estimation."
    ),
    status_label="SQLite + ML Live",
    status_variant="ready",
)

jobs_df = load_jobs()
salary_df = load_salary_records()
skills_df = load_skills()
job_skills_df = load_job_skills()

if salary_df.empty:
    render_empty_state("Salary Data Unavailable", "Could not load `salary_records` from SQLite.")
    st.stop()

cov = salary_analytics.salary_coverage_summary(jobs_df, salary_df)
currencies = list(cov["valid_by_currency"].keys()) or ["USD"]

c_cur, c_n = st.columns([1.2, 1])
currency = c_cur.selectbox(
    "Currency Cohort (Never Mixed)",
    currencies,
    index=currencies.index("USD") if "USD" in currencies else 0,
    format_func=lambda c: f"{c} ({cov['valid_by_currency'].get(c, 0):,} valid records)",
)
min_n = c_n.slider("Minimum Sample Size (n)", min_value=10, max_value=100, value=30, step=10)

cohort_df, dist_meta = salary_analytics.salary_distribution(salary_df, currency=currency, apply_outlier_bounds=True)
stats = dist_meta.get("stats") or {}

render_kpi_row(
    (
        (f"Valid {currency} Cohort", f"{stats.get('sample_size', 0):,}", f"{dist_meta.get('outliers_excluded', 0):,} outliers screened"),
        (f"Median ({currency}/yr)", f"{currency} {stats.get('median', 0):,.0f}" if stats else "—", "Annualized midpoint"),
        (f"IQR P25–P75 ({currency})", f"{stats.get('p25', 0):,.0f} – {stats.get('p75', 0):,.0f}" if stats else "—", "Middle 50% band"),
        ("Excluded Invalid", f"{cov['excluded_records']:,}", f"Of {cov['jobs_with_salary_fields']:,} salary rows"),
    )
)
st.caption(
    f"Overall dataset salary coverage: **{cov['coverage_pct']:.2f}%** ({cov['missing_salary_pct']:.2f}% missing). "
    f"All amounts above are strictly **{currency} annualized** (original currency preserved; no assumed FX conversions)."
)

tab_dist, tab_roles, tab_geo, tab_skills, tab_pred = st.tabs(
    ["Distribution & Audit", "By Job Role", "By Country", "By Skill", "USD Salary Estimator (ML)"]
)

with tab_dist:
    st.plotly_chart(
        chart_builder.build_salary_histogram(
            cohort_df,
            currency=currency,
            title=f"Annualized Salary Distribution ({currency})",
            subtitle=f"Bounds applied: {dist_meta.get('bounds_applied')} · Source unit mix: {dist_meta.get('source_frequency_mix')}",
        ),
        width="stretch",
    )
    excl_df = pd.DataFrame(
        [{"validation_flag": k, "records": v} for k, v in cov["exclusion_breakdown"].items()]
    )
    if not excl_df.empty:
        st.markdown("**Excluded Unreliable Records Breakdown (All Currencies)**")
        st.dataframe(excl_df, width="stretch", hide_index=True)

with tab_roles:
    sort_opt = st.radio("Rank roles by", ["sample_size", "median_annual"], horizontal=True, format_func=lambda s: "Most Postings" if s == "sample_size" else "Highest Median")
    roles_sal, _ = salary_analytics.salary_by_job_role(
        jobs_df, salary_df, currency=currency, min_sample_size=min_n, top_n=18, sort_by=sort_opt
    )
    st.plotly_chart(
        chart_builder.build_salary_range_chart(
            roles_sal,
            label_col="job_role",
            currency=currency,
            title=f"P25–Median–P75 Salary Ranges by Role ({currency}/yr)",
            subtitle=f"Filtered to roles with n ≥ {min_n} valid postings",
        ),
        width="stretch",
    )
    st.dataframe(roles_sal, width="stretch", hide_index=True)

with tab_geo:
    c_sal, _ = salary_analytics.salary_by_country(jobs_df, salary_df, currency=currency, min_sample_size=min_n, top_n=15)
    st.plotly_chart(
        chart_builder.build_salary_range_chart(
            c_sal,
            label_col="country",
            currency=currency,
            title=f"Annualized Salary Comparison by Country ({currency}/yr)",
            subtitle=f"ISO-2 verified countries with n ≥ {min_n}",
        ),
        width="stretch",
    )
    st.dataframe(c_sal, width="stretch", hide_index=True)

with tab_skills:
    sk_sal, _ = salary_analytics.salary_by_skill(
        jobs_df, job_skills_df, skills_df, salary_df, currency=currency, min_sample_size=min_n, top_n=20
    )
    st.plotly_chart(
        chart_builder.build_salary_range_chart(
            sk_sal,
            label_col="skill_name",
            currency=currency,
            title=f"Highest-Median Skills ({currency}/yr)",
            subtitle=f"Requires n ≥ {min_n}; note single-employer batch postings can narrow IQR",
        ),
        width="stretch",
    )
    st.dataframe(sk_sal, width="stretch", hide_index=True)

with tab_pred:
    sal_bundle = load_salary_model_bundle()
    ml_summary = load_json_report("ml_evaluation_summary.json")
    sal_info = ml_summary.get("salary_prediction", {})

    if not sal_bundle:
        render_empty_state(
            "Salary Model Unavailable",
            "Run `python scripts/run_models.py` to train and save `salary_predictor_usd.joblib`.",
        )
    else:
        metrics = sal_bundle.get("metrics", {})
        st.info(
            f"**Validated Model:** `{sal_bundle.get('model_name')}` — trained strictly on "
            f"`multi_ats_job_postings` USD (`n = 33,721` train / `9,121` held-out test, "
            f"employer-grouped split). **R² = {metrics.get('r2')} · RMSE = USD {metrics.get('rmse', 0):,.0f} · "
            f"MAE = USD {metrics.get('mae', 0):,.0f}**. Estimate only — not a guaranteed salary offer."
        )

        with st.form("usd_salary_estimator"):
            p1, p2, p3 = st.columns(3)
            in_title = p1.text_input("Job Title", value="Software Engineer")
            in_country = p2.selectbox("Country", ["United States", "Canada", "United Kingdom", "India", "Germany", "France", "Australia", "Unspecified"])
            in_exp = p3.selectbox("Experience Level", ["Entry", "Mid", "Senior", "Lead", "Director", "Intern", "Unspecified"], index=2)
            p4, p5 = st.columns(2)
            in_emp = p4.selectbox("Employment Type", ["Full-time", "Part-time", "Contract", "Internship", "Unspecified"])
            in_wm = p5.selectbox("Work Model", ["On-site", "Hybrid", "Remote", "Unspecified"])
            in_skills = st.text_input("Key Skills (comma-separated)", value="Python, SQL, Amazon Web Services, Docker")
            submitted = st.form_submit_button("Estimate Annual USD Salary", type="primary")

        if submitted:
            skill_list = [s.strip() for s in in_skills.split(",") if s.strip()]
            sample_df = pd.DataFrame(
                [
                    {
                        "title_text": in_title.strip().lower(),
                        "skills_text": " | ".join(skill_list),
                        "skill_count": float(len(skill_list)),
                        "country_cat": in_country,
                        "experience_level": in_exp,
                        "employment_type": in_emp,
                        "work_model": in_wm,
                    }
                ]
            )
            est = float(sal_bundle["pipeline"].predict(sample_df)[0])
            mae = float(metrics.get("mae", 0))
            st.metric(
                label="Estimated Annual Base Salary (USD)",
                value=f"USD ${est:,.0f} / yr",
                delta=f"± USD ${mae:,.0f} typical MAE error band",
                delta_color="off",
            )

        comp_df = pd.DataFrame(sal_info.get("model_comparison", []))
        if not comp_df.empty:
            st.plotly_chart(
                model_evaluation.plot_model_comparison(
                    comp_df,
                    metric_col="rmse",
                    title="Salary Model Comparison — Held-Out Test RMSE (USD)",
                    subtitle="Lower RMSE is better (GroupShuffleSplit by company_name)",
                ),
                width="stretch",
            )
            st.dataframe(comp_df, width="stretch", hide_index=True)
