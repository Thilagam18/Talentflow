"""Module 1: Workforce Overview — fast, flicker-free global labor-market dashboard."""

from __future__ import annotations

import streamlit as st

from src.analytics import chart_builder
from src.auth.auth_ui import get_current_user
from src.ui.components import render_empty_state, render_kpi_row, render_page_header
from src.ui.data_service import (
    PLOTLY_CONFIG,
    compute_overview_bundle,
    get_workforce_filter_options,
    load_jobs,
)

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
        "Could not load `jobs` from Parquet (`data/processed/jobs.parquet`) or SQLite (`data/talentflow.db`). "
        "Locally, run `python prepare_dataset.py`. On Streamlit Community Cloud, set `TALENTFLOW_DATA_BASE_URL` "
        "in App Settings → Secrets pointing to your public release assets containing the processed Parquet files.",
    )
    st.stop()

opts = get_workforce_filter_options()

# Form prevents jarring partial reruns while picking multiple filters
with st.expander("Filters & Scope", expanded=False):
    with st.form("overview_filters_form", border=False):
        f1, f2, f3, f4 = st.columns(4, gap="medium")
        selected_source = f1.selectbox("Dataset Source", opts["sources"], index=0)
        selected_countries = f2.multiselect("Country (ISO-2 verified)", opts["countries"])
        selected_wm = f3.multiselect("Work Arrangement", opts["work_models"])
        selected_emp = f4.multiselect("Employment Type", opts["emp_types"])

        r1, r2, r3 = st.columns([2, 1, 1], gap="medium")
        role_query = r1.text_input("Search Job Role", placeholder="e.g., software engineer, data, nurse")
        selected_exp = r2.multiselect("Experience Level", opts["exp_levels"])
        use_date_filter = r3.checkbox("Filter by posting month", value=False)

        ym_range = None
        if use_date_filter and opts["months"]:
            d1, d2 = st.columns(2)
            start_ym = d1.selectbox("From Month", opts["months"], index=max(0, len(opts["months"]) - 12))
            end_ym = d2.selectbox("To Month", opts["months"], index=len(opts["months"]) - 1)
            ym_range = (min(start_ym, end_ym), max(start_ym, end_ym))

        btn_col1, btn_col2, _ = st.columns([1, 1, 4])
        apply_clicked = btn_col1.form_submit_button("Apply Filters", type="primary", width="stretch")
        reset_clicked = btn_col2.form_submit_button("Reset", width="stretch")

if reset_clicked:
    st.session_state["ov_filter_state"] = {
        "source_key": "All Sources",
        "countries": (),
        "role_query": "",
        "employment_types": (),
        "work_models": (),
        "experience_levels": (),
        "ym_range": None,
    }
elif apply_clicked or "ov_filter_state" not in st.session_state:
    st.session_state["ov_filter_state"] = {
        "source_key": selected_source,
        "countries": tuple(selected_countries),
        "role_query": role_query,
        "employment_types": tuple(selected_emp),
        "work_models": tuple(selected_wm),
        "experience_levels": tuple(selected_exp),
        "ym_range": ym_range,
    }

fs = st.session_state["ov_filter_state"]
bundle = compute_overview_bundle(
    fs["source_key"],
    fs["countries"],
    fs["role_query"],
    fs["employment_types"],
    fs["work_models"],
    fs["experience_levels"],
    fs["ym_range"],
)

if bundle["empty"]:
    render_empty_state(
        "No Matching Postings",
        "Your current filter combination returned 0 postings. Click Reset inside Filters & Scope to restore all data.",
    )
    st.stop()

kpis = bundle["kpis"]
render_kpi_row(
    (
        ("Total Job Postings", f"{kpis['total_postings']:,}", f"{kpis['sources_count']} active source(s)"),
        ("Unique Companies", f"{kpis['unique_companies']:,}", "Non-null employer names"),
        ("ISO-2 Countries", f"{kpis['unique_countries_iso2']:,}", f"Top: {kpis['top_country'] or '—'}"),
        ("Unique Job Roles", f"{kpis['unique_roles']:,}", f"Top: {str(kpis['top_role'] or '—')[:28]}"),
    )
)
st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

countries_df = bundle["countries_df"]
col_map, col_rank = st.columns([1.35, 1], gap="medium")
with col_map:
    st.plotly_chart(
        chart_builder.build_choropleth_map(
            countries_df,
            country_col="country",
            value_col="posting_count",
            title="Global Job-Posting Distribution",
            subtitle="ISO-3 verified country mappings only",
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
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
        config=PLOTLY_CONFIG,
    )

col_roles, col_comp = st.columns(2, gap="medium")
with col_roles:
    st.plotly_chart(
        chart_builder.build_horizontal_ranking_chart(
            bundle["roles_df"],
            label_col="job_role",
            value_col="posting_count",
            title="Most Advertised Job Roles",
            subtitle="Normalized job titles",
            value_label="Postings",
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
    )
with col_comp:
    st.plotly_chart(
        chart_builder.build_horizontal_ranking_chart(
            bundle["companies_df"],
            label_col="company_name",
            value_col="posting_count",
            title="Top Hiring Companies",
            subtitle="By advertised posting volume",
            value_label="Postings",
            color_hex="#0D9488",
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
    )

col_wm, col_emp = st.columns(2, gap="medium")
with col_wm:
    st.plotly_chart(
        chart_builder.build_donut_chart(
            bundle["wm_df"],
            label_col="work_model",
            value_col="posting_count",
            title="Work Arrangement Split",
            subtitle=f"Coverage: {kpis['work_model_coverage_pct']:.1f}% of filtered postings",
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
    )
with col_emp:
    st.plotly_chart(
        chart_builder.build_bar_chart(
            bundle["emp_df"],
            x="employment_type",
            y="posting_count",
            title="Employment Type Distribution",
            x_title="",
            y_title="Postings",
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
    )

with st.expander("Industry Breakdown (Coverage-Checked)", expanded=False):
    ind_df, ind_meta = bundle["ind_df"], bundle["ind_meta"]
    if ind_meta["warning"]:
        st.warning(ind_meta["warning"])
    if not ind_df.empty:
        st.dataframe(ind_df, width="stretch", hide_index=True)
    else:
        st.info("No industry values available for the current filter selection.")

st.caption(
    "Sources: Multi-ATS Global Job Postings (June 2026, CC BY 4.0) and "
    "HeadcountLabs Tech Jobs (2026-10-19, ODbL 1.0)."
)
