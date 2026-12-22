"""Module 3: Employment Trend Diagnostics & Job-Role Clustering Intelligence."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics import chart_builder, employment_analytics
from src.models import demand_forecasting, model_evaluation
from src.ui.components import render_empty_state, render_kpi_row, render_page_header
from src.ui.data_service import (
    load_clustering_model_bundle,
    load_job_skills,
    load_jobs,
    load_json_report,
    load_monthly_demand,
)

render_page_header(
    eyebrow="Module 03 · Intelligence",
    title="Employment Trend Prediction",
    subtitle=(
        "Historical posting-volume diagnostics, strict forecasting feasibility gating, "
        "and unsupervised TF-IDF + K-Means job-role cluster intelligence."
    ),
    status_label="Feasibility Gated",
    status_variant="pending",
)

jobs_df = load_jobs()
monthly_df = load_monthly_demand()

if jobs_df.empty or monthly_df.empty:
    render_empty_state(
        "Trend Data Unavailable",
        "Could not load `jobs` / `monthly_demand` from SQLite.",
    )
    st.stop()

feas = employment_analytics.assess_trend_feasibility(monthly_df, jobs_df)
render_kpi_row(
    (
        ("Forecast Eligible", "No (Gated)", "Snapshot / survivorship bias"),
        ("NextGig Dated %", f"{100 - feas['sources'].get('multi_ats_job_postings', {}).get('missing_date_pct', 100):.1f}%", "90.8% in 2026-06"),
        ("HeadcountLabs Months", str(feas["sources"].get("headcountlabs_subset", {}).get("distinct_months", 0)), "Active listings only"),
        ("Clustering Artifact", "k = 12 Ready" if load_clustering_model_bundle() else "Not found", "40,000 postings"),
    )
)
st.warning(
    "**Why future employment forecasts are disabled:** Neither acquired dataset represents "
    "unbiased longitudinal hiring history. `multi_ats_job_postings` is a June 2026 snapshot "
    "(`~81.5%` missing dates), while `headcountlabs_subset` contains only active/surviving listings "
    "captured in Sep–Oct 2026 (earlier `posted_at` months show severe survivorship bias). "
    "Generating synthetic predictions would be misleading."
)

tab_vol, tab_slices, tab_clusters = st.tabs(
    ["Observed Posting Volume", "Role & Country Diagnostics", "Job-Role Clusters (ML)"]
)

with tab_vol:
    c1, c2 = st.columns([2, 1])
    src_pick = c1.selectbox(
        "Inspect source",
        ["headcountlabs_subset", "multi_ats_job_postings"],
        format_func=lambda s: "HeadcountLabs Tech Jobs (2026-10 snapshot)" if s == "headcountlabs_subset" else "NextGig-Rocks Multi-ATS (2026-06 snapshot)",
    )
    freq_pick = c2.radio("Aggregation", ["M", "Y"], horizontal=True, format_func=lambda x: "Monthly" if x == "M" else "Yearly")

    vol_df, vol_meta = employment_analytics.posting_volume_over_time(
        monthly_df,
        source_key=src_pick,
        freq=freq_pick,
        start_month="2024-01" if freq_pick == "M" else None,
    )
    st.plotly_chart(
        chart_builder.build_line_chart(
            vol_df,
            x="period",
            y="posting_count",
            title="Observed Job-Posting Counts (Snapshot Diagnostics Only)",
            subtitle=vol_meta["note"],
            x_title="Period",
            y_title="Observed Postings",
        ),
        width="stretch",
    )

    series = demand_forecasting.build_monthly_series(jobs_df, source_key=src_pick)
    gate_res = demand_forecasting.run_demand_forecast(
        series, monthly_eligibility_df=monthly_df, source_key=src_pick
    )
    st.markdown(f"**Forecasting Pipeline Status:** `{gate_res['status']}` — {gate_res['feasibility']['reason']}")
    with st.expander("Recent Month-over-Month Diagnostic Deltas (Not Employment Growth)"):
        deltas = employment_analytics.period_change_diagnostics(monthly_df, source_key=src_pick, window_months=8)
        st.dataframe(deltas, width="stretch", hide_index=True)

with tab_slices:
    dim_pick = st.radio(
        "Compare observed postings by",
        ["country", "normalized_title"],
        horizontal=True,
        format_func=lambda x: "Top Countries" if x == "country" else "Top Job Roles",
    )
    comp_df = employment_analytics.compare_posting_volume_by_dimension(
        jobs_df,
        dimension=dim_pick,
        source_key="headcountlabs_subset",
        top_n=5,
        start_month="2025-07",
        end_month="2026-10",
    )
    st.plotly_chart(
        chart_builder.build_line_chart(
            comp_df,
            x="period",
            y="posting_count",
            color=dim_pick,
            title=f"Observed Posting Counts by {'Country' if dim_pick == 'country' else 'Job Role'} (HeadcountLabs Snapshot)",
            subtitle="Survivorship-biased active-listing dates — descriptive only, NOT hiring growth",
        ),
        width="stretch",
    )

    # Skill-level forecast check demo
    skill_query = st.text_input("Check forecasting feasibility for a skill", value="Python")
    st.caption(
        f"Skill-level forecasting for **{skill_query}** is also gated until longitudinal "
        "monthly snapshots are collected (NextGig-Rocks holds ~90% of dated skill postings in `2026-06`)."
    )

with tab_clusters:
    ml_summary = load_json_report("ml_evaluation_summary.json")
    clus_info = ml_summary.get("job_clustering", {})
    clus_bundle = load_clustering_model_bundle()

    if not clus_bundle or not clus_info:
        render_empty_state(
            "Clustering Artifact Unavailable",
            "Run `python scripts/run_models.py` to train and save `job_role_clustering.joblib`.",
        )
    else:
        st.success(
            f"Loaded `job_role_clustering.joblib` — **{clus_info.get('records_clustered', 0):,}** postings "
            f"grouped into **k = {clus_info.get('best_k')}** clusters "
            f"(Silhouette: **{clus_info.get('best_metrics', {}).get('silhouette_score')}** · "
            f"Davies-Bouldin: **{clus_info.get('best_metrics', {}).get('davies_bouldin')}**)."
        )
        col_k, col_p = st.columns(2, gap="medium")
        with col_k:
            k_eval_df = pd.DataFrame(clus_info.get("k_evaluation", []))
            st.plotly_chart(
                model_evaluation.plot_model_comparison(
                    k_eval_df.assign(model="k=" + k_eval_df["k"].astype(str)),
                    metric_col="silhouette_score",
                    title="K-Means Silhouette Score Sweep",
                    subtitle="Higher silhouette indicates tighter, better-separated clusters",
                ),
                width="stretch",
            )
        with col_p:
            profiles_df = pd.DataFrame(clus_info.get("cluster_profiles", []))
            st.plotly_chart(
                chart_builder.build_horizontal_ranking_chart(
                    profiles_df,
                    label_col="cluster_label",
                    value_col="job_count",
                    title="Job Postings per Discovered Cluster",
                    value_label="Postings",
                ),
                width="stretch",
            )

        st.markdown("**Discovered Role Clusters (Derived From Actual Titles & Skills)**")
        st.dataframe(profiles_df, width="stretch", hide_index=True)

        # Interactive live cluster classifier
        with st.expander("Try Live Cluster Assignment", expanded=False):
            test_text = st.text_input("Enter job title & skills", value="Data Engineer Python SQL Airflow AWS")
            if test_text.strip():
                vec = clus_bundle["text_pipeline"].transform([test_text])
                cid = int(clus_bundle["kmeans"].predict(vec)[0])
                lbl = clus_bundle["cluster_labels"].get(cid, f"Cluster {cid}")
                st.info(f"Assigned Cluster: **{lbl}**")
