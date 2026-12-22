"""Module 1: Workforce Overview — interactive global labor-market dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics import chart_builder, workforce_analytics
from src.auth.auth_ui import get_current_user
from src.ui.components import render_empty_state, render_kpi_row, render_page_header
from src.ui.data_service import apply_job_filters, load_jobs

_user = get_current_user()
_greeting = (
    f"Welcome back, {_user['full_name']} · "
    if isinstance(_user, dict) and _user.get("full_name") and not _user.get("is_guest")
    else ""
)

render_page_header(
    eyebrow="Module 01 · Intelligence",
    title="Workforce Overview",
    subtitle=(
        f"{_greeting}Explore verified job postings across companies, geographies, roles, "
        "employment types, and work arrangements."
    ),
    status_label="Live Data",
    status_variant="ready",
)

jobs_raw = load_jobs()
if jobs_raw.empty:
    render_empty_state(
        "Dataset Unavailable",
        "Could not load `jobs` from SQLite (`data/talentflow.db`) or processed Parquet (`data/processed/jobs.parquet`). "
        "Locally, run `python prepare_dataset.py`. On Streamlit Community Cloud, set `TALENTFLOW_DATA_BASE_URL` "
        "in App Settings → Secrets pointing to your public release assets containing the processed Parquet files.",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Filter Controls
# ---------------------------------------------------------------------------
with st.expander("Filters & Scope", expanded=True):
    f1, f2, f3, f4 = st.columns(4, gap="medium")
    sources = ["All Sources"] + sorted(jobs_raw["source_key"].dropna().unique().tolist())
    selected_source = f1.selectbox("Dataset Source", sources, index=0)

    iso_countries = sorted(
        jobs_raw.loc[jobs_raw["country_iso2"].notna(), "country"].dropna().unique().tolist()
    )
    selected_countries = f2.multiselect("Country (ISO-2 verified)", iso_countries)

    work_models = sorted(jobs_raw["work_model"].dropna().unique().tolist())
    selected_wm = f3.multiselect("Work Arrangement", work_models)

    emp_opts = jobs_raw["employment_type"].dropna().value_counts().head(12).index.tolist()
    selected_emp = f4.multiselect("Employment Type", emp_opts)

    r1, r2, r3 = st.columns([2, 1, 1], gap="medium")
    role_query = r1.text_input("Search Job Role (substring)", placeholder="e.g., software engineer, data, nurse")
    exp_opts = sorted(jobs_raw["experience_level"].dropna().unique().tolist())
    selected_exp = r2.multiselect("Experience Level", exp_opts)

    use_date_filter = r3.checkbox("Filter by posting month", value=False)
    ym_range = None
    if use_date_filter:
        valid_ym = sorted(jobs_raw["year_month"].dropna().unique().tolist())
        if valid_ym:
            d1, d2 = st.columns(2)
            start_ym = d1.selectbox("From Month", valid_ym, index=max(0, len(valid_ym) - 12))
            end_ym = d2.selectbox("To Month", valid_ym, index=len(valid_ym) - 1)
            ym_range = (min(start_ym, end_ym), max(start_ym, end_ym))

filtered = apply_job_filters(
    jobs_raw,
    source_key=selected_source,
    countries=selected_countries or None,
    role_query=role_query,
    employment_types=selected_emp or None,
    work_models=selected_wm or None,
    experience_levels=selected_exp or None,
    year_month_range=ym_range,
)

if filtered.empty:
    render_empty_state(
        "No Matching Postings",
        "Your current filter combination returned 0 postings. Clear one or more filters to view data.",
    )
    st.stop()

# ---------------------------------------------------------------------------
# KPI Cards
# ---------------------------------------------------------------------------
kpis = workforce_analytics.compute_workforce_kpis(filtered)
render_kpi_row(
    (
        ("Total Job Postings", f"{kpis['total_postings']:,}", f"{kpis['sources_count']} active source(s)"),
        ("Unique Companies", f"{kpis['unique_companies']:,}", "Non-null employer names"),
        ("ISO-2 Countries", f"{kpis['unique_countries_iso2']:,}", f"Top: {kpis['top_country'] or '—'}"),
        ("Unique Job Roles", f"{kpis['unique_roles']:,}", f"Top: {str(kpis['top_role'] or '—')[:28]}"),
    )
)
st.markdown("<div style='height: 1.15rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Geographic & Role Visualizations
# ---------------------------------------------------------------------------
countries_df = workforce_analytics.jobs_by_country(filtered, top_n=60, iso_only=True)
col_map, col_rank = st.columns([1.35, 1], gap="medium")
with col_map:
    st.plotly_chart(
        chart_builder.build_choropleth_map(
            countries_df,
            country_col="country",
            value_col="posting_count",
            title="Global Job-Posting Distribution",
            subtitle="ISO-2 verified country mappings only",
        ),
        width="stretch",
    )
with col_rank:
    st.plotly_chart(
        chart_builder.build_horizontal_ranking_chart(
            countries_df.head(15),
            label_col="country",
            value_col="posting_count",
            title="Top 15 Countries by Postings",
            value_label="Job Postings",
        ),
        width="stretch",
    )

col_roles, col_comp = st.columns(2, gap="medium")
with col_roles:
    roles_df = workforce_analytics.top_job_roles(filtered, top_n=15)
    st.plotly_chart(
        chart_builder.build_horizontal_ranking_chart(
            roles_df,
            label_col="job_role",
            value_col="posting_count",
            title="Most Advertised Job Roles",
            subtitle="Normalized job titles",
            value_label="Postings",
        ),
        width="stretch",
    )
with col_comp:
    companies_df = workforce_analytics.top_companies(filtered, top_n=15)
    st.plotly_chart(
        chart_builder.build_horizontal_ranking_chart(
            companies_df,
            label_col="company_name",
            value_col="posting_count",
            title="Top Hiring Companies",
            subtitle="By advertised posting volume",
            value_label="Postings",
            color_hex="#0D9488",
        ),
        width="stretch",
    )

col_wm, col_emp = st.columns(2, gap="medium")
with col_wm:
    wm_df = workforce_analytics.work_model_distribution(filtered)
    st.plotly_chart(
        chart_builder.build_donut_chart(
            wm_df,
            label_col="work_model",
            value_col="posting_count",
            title="Work Arrangement Split",
            subtitle=f"Coverage: {kpis['work_model_coverage_pct']:.1f}% of filtered postings",
        ),
        width="stretch",
    )
with col_emp:
    emp_df = workforce_analytics.employment_type_distribution(filtered, top_n=10)
    st.plotly_chart(
        chart_builder.build_bar_chart(
            emp_df,
            x="employment_type",
            y="posting_count",
            title="Employment Type Distribution",
            x_title="",
            y_title="Postings",
        ),
        width="stretch",
    )

# Industry Coverage Disclosure
with st.expander("Industry Breakdown (Coverage-Checked)", expanded=False):
    ind_df, ind_meta = workforce_analytics.jobs_by_industry(filtered, top_n=15)
    if ind_meta["warning"]:
        st.warning(ind_meta["warning"])
    if not ind_df.empty:
        st.dataframe(ind_df, width="stretch", hide_index=True)
    else:
        st.info("No industry values available for the current filter selection.")

st.caption(
    "Sources: Multi-ATS Global Job Postings (June 2026, CC BY 4.0) and "
    "HeadcountLabs Tech Jobs (2026-10-19, ODbL 1.0). All counts are queried dynamically from SQLite."
)
