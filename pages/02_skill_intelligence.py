"""Module 2: Skill Intelligence — cached, fast demand, heatmaps & co-occurrence."""

from __future__ import annotations

import streamlit as st

from src.analytics import chart_builder
from src.ui.components import render_empty_state, render_kpi_row, render_page_header
from src.ui.data_service import (
    PLOTLY_CONFIG,
    get_cached_cooccurrence,
    get_cached_country_skills,
    get_cached_emerging_feasibility,
    get_cached_onet_summary,
    get_cached_skill_heatmaps,
    get_cached_top_skills,
    load_job_skills,
    load_jobs,
    load_skills,
)

render_page_header(
    eyebrow="Module 02 · Intelligence",
    title="Skill Intelligence",
    subtitle=(
        "Skill demand rankings, technical vs. non-technical breakdowns, role/country "
        "heatmaps, co-occurrence pairs, and O*NET 31.1 technology benchmarks."
    ),
    status_label="Live Data",
    status_variant="ready",
)

jobs_df = load_jobs()
skills_df = load_skills()
job_skills_df = load_job_skills()

if skills_df.empty or job_skills_df.empty:
    render_empty_state(
        "Skill Data Unavailable",
        "Could not load `skills` / `job_skills`. Run `python prepare_dataset.py` or configure cloud data URL.",
    )
    st.stop()

annotated_jobs = int(jobs_df["skills_required_raw"].notna().sum()) if "skills_required_raw" in jobs_df.columns else 0
observed_skills = int((skills_df["mention_count"] > 0).sum()) if "mention_count" in skills_df.columns else len(skills_df)
onet_matched = int(((skills_df["in_onet"] == 1) & (skills_df["mention_count"] > 0)).sum()) if "in_onet" in skills_df.columns else 0

render_kpi_row(
    (
        ("Unified Skills", f"{len(skills_df):,}", f"{observed_skills:,} observed in postings"),
        ("Job-Skill Links", f"{len(job_skills_df):,}", "Parsed from NextGig-Rocks"),
        ("Skill-Annotated Postings", f"{annotated_jobs:,}", "Denominator for demand share %"),
        ("Exact O*NET Matches", f"{onet_matched:,}", "Mapped to O*NET 31.1"),
    )
)
st.info(
    "Skill share percentages use `multi_ats_job_postings` skill-annotated postings as the "
    "denominator because HeadcountLabs public Parquet excludes skill/description text."
)

tab_demand, tab_matrix, tab_co, tab_onet, tab_emerging = st.tabs(
    [
        "Top Skills & Type Split",
        "Role & Country Heatmaps",
        "Co-occurrence Pairs",
        "O*NET 31.1 Taxonomy",
        "Emerging Skills Check",
    ]
)

with tab_demand:
    top_n = st.slider("Number of skills to display", min_value=10, max_value=30, value=20, step=5)
    c_all, c_split = st.columns([1.2, 1], gap="medium")
    with c_all:
        top_all = get_cached_top_skills(top_n=top_n, skill_type=None)
        st.plotly_chart(
            chart_builder.build_horizontal_ranking_chart(
                top_all,
                label_col="skill_name",
                value_col="mention_count",
                title=f"Top {top_n} Most Demanded Skills",
                subtitle="Across all skill-annotated postings",
                value_label="Posting Mentions",
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with c_split:
        skill_mode = st.radio(
            "Filter by classification",
            ["technical", "non_technical"],
            horizontal=True,
            format_func=lambda x: "Technical Skills" if x == "technical" else "Non-Technical / Soft Skills",
        )
        typed_df = get_cached_top_skills(top_n=15, skill_type=skill_mode)
        st.plotly_chart(
            chart_builder.build_horizontal_ranking_chart(
                typed_df,
                label_col="skill_name",
                value_col="mention_count",
                title=f"Top 15 {'Technical' if skill_mode == 'technical' else 'Non-Technical'} Skills",
                subtitle="Classified via O*NET 31.1 + documented keyword rules",
                value_label="Posting Mentions",
                color_hex="#0D9488" if skill_mode == "technical" else "#475569",
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    st.dataframe(top_all, width="stretch", hide_index=True)

with tab_matrix:
    r_mat, c_mat = get_cached_skill_heatmaps()
    st.plotly_chart(
        chart_builder.build_heatmap(
            r_mat,
            title="Skill Demand by Top Job Roles",
            subtitle="Mention counts across top 10 skill-annotated roles",
            x_title="Skill",
            y_title="Normalized Job Role",
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
    )

    iso_countries = sorted(
        jobs_df.loc[
            jobs_df["country_iso2"].notna() & jobs_df["skills_required_raw"].notna(),
            "country",
        ]
        .dropna()
        .unique()
        .tolist()
    )
    selected_c = st.selectbox("Inspect single country (or All for heatmap)", ["All Countries (Heatmap)"] + iso_countries)
    if selected_c == "All Countries (Heatmap)":
        st.plotly_chart(
            chart_builder.build_heatmap(
                c_mat,
                title="Skill Demand by Top Countries",
                subtitle="ISO-2 verified countries",
                x_title="Skill",
                y_title="Country",
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    else:
        c_df = get_cached_country_skills(country=selected_c, top_skills=15)
        st.plotly_chart(
            chart_builder.build_horizontal_ranking_chart(
                c_df,
                label_col="skill_name",
                value_col="mention_count",
                title=f"Top Skills in {selected_c}",
                value_label="Posting Mentions",
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

with tab_co:
    pairs_df = get_cached_cooccurrence(top_skills_pool=25, top_pairs=20)
    st.plotly_chart(
        chart_builder.build_cooccurrence_chart(
            pairs_df,
            title="Top Co-Occurring Skill Pairs",
            subtitle="Pairs appearing together inside the same job posting (sparse matrix exact count)",
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
    )
    st.dataframe(pairs_df, width="stretch", hide_index=True)

with tab_onet:
    occ_dist = get_cached_onet_summary(top_n=15)
    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        st.plotly_chart(
            chart_builder.build_horizontal_ranking_chart(
                occ_dist["top_hot_tools"],
                label_col="skill_name",
                value_col="occupation_count",
                title="Top O*NET 31.1 Hot Technologies",
                subtitle="Count of O*NET occupations citing tool",
                value_label="Occupations",
                color_hex="#0D9488",
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with col_b:
        st.markdown("**O*NET Competency Category Summary**")
        st.dataframe(occ_dist["by_category"], width="stretch", hide_index=True)
        st.markdown("**Most Skill-Intensive O*NET Occupations**")
        st.dataframe(occ_dist["top_occupations"].head(10), width="stretch", hide_index=True)

with tab_emerging:
    feas = get_cached_emerging_feasibility()
    st.warning(
        f"**Emerging-skill growth analysis is gated (`feasible = {feas['feasible']}`).**\n\n"
        f"{feas['reason']}"
    )
    st.markdown(
        f"- **Distinct months with dated skill postings:** `{feas['months_with_skills']}`\n"
        f"- **Dominant snapshot month:** `{feas['dominant_month']}` (`{feas['dominant_month_share_pct']}%`)"
    )
