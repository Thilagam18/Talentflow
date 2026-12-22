"""Module 7: Intelligence Reports — executive downloadable ReportLab PDF briefings."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

import config
from src.analytics import salary_analytics, skill_analytics, workforce_analytics
from src.recommendations import learning_priority, skill_gap
from src.reports import generate_pdf_report
from src.ui.components import render_empty_state, render_kpi_row, render_page_header
from src.ui.data_service import (
    get_cached_role_profiles,
    load_dataset_sources,
    load_job_skills,
    load_jobs,
    load_salary_records,
    load_skills,
)

render_page_header(
    eyebrow="Module 07 · Reporting",
    title="Intelligence Reports",
    subtitle=(
        "Generate and download audit-ready ReportLab PDF briefings with selected filters, "
        "verified metrics, vector charts, dataset licenses, and methodology caveats."
    ),
    status_label="ReportLab PDF",
    status_variant="ready",
)

jobs_df = load_jobs()
skills_df = load_skills()
job_skills_df = load_job_skills()
salary_df = load_salary_records()
sources_df = load_dataset_sources()

if jobs_df.empty:
    render_empty_state("Database Unavailable", "Run `python prepare_dataset.py` before generating PDF reports.")
    st.stop()

existing_pdfs = sorted(config.REPORTS_OUTPUT_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
render_kpi_row(
    (
        ("Report Engine", "ReportLab", "Vector charts (no Kaleido)"),
        ("Available Templates", "5", "Global, Country, Skill, Salary, Gap"),
        ("Saved Local PDFs", str(len(existing_pdfs)), "In outputs/reports/"),
        ("Provenance Sources", str(len(sources_df)), "Licenses embedded in PDF"),
    )
)
st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

report_type = st.selectbox(
    "Choose Report Type",
    [
        "Global Workforce Report",
        "Country-Specific Report",
        "Skill Demand Report",
        "Salary Intelligence Report",
        "Personal Skill-Gap Report",
    ],
)

selected_country = None
selected_currency = "USD"
target_role_input = "Data Analyst"
manual_skills_input = "Python, SQL, Microsoft Excel"

if report_type == "Country-Specific Report":
    iso_countries = sorted(jobs_df.loc[jobs_df["country_iso2"].notna(), "country"].dropna().unique().tolist())
    default_idx = iso_countries.index("India") if "India" in iso_countries else (iso_countries.index("United States") if "United States" in iso_countries else 0)
    selected_country = st.selectbox("Select Country", iso_countries, index=default_idx)
elif report_type == "Salary Intelligence Report":
    cov = salary_analytics.salary_coverage_summary(jobs_df, salary_df)
    currencies = list(cov["valid_by_currency"].keys()) or ["USD"]
    selected_currency = st.selectbox("Select Currency Cohort", currencies, index=0)
elif report_type == "Personal Skill-Gap Report":
    saved_profile = st.session_state.get("user_profile")
    saved_role = st.session_state.get("target_role", "Data Analyst")
    c1, c2 = st.columns(2)
    target_role_input = c1.text_input("Target Role", value=saved_role)
    default_sk = ", ".join(saved_profile.all_skill_names) if isinstance(saved_profile, skill_gap.UserSkillProfile) and saved_profile.all_skill_names else "Python, SQL, Microsoft Excel, Communication"
    manual_skills_input = c2.text_input("Your Skills (comma-separated)", value=default_sk)

if st.button("Generate PDF Briefing", type="primary"):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    common_limitations = [
        "Forecasting is disabled: NextGig-Rocks (2026-06) and HeadcountLabs (2026-10) are point-in-time snapshots, not longitudinal hiring series.",
        "Industry coverage is only 1.74% (7,059 / 406,294 postings) and is not representative of all postings.",
        "Full ESCO CSV requires manual email registration on the official EC portal; O*NET 31.1 is used as the active taxonomy.",
    ]

    if report_type == "Global Workforce Report":
        k = workforce_analytics.compute_workforce_kpis(jobs_df)
        roles = workforce_analytics.top_job_roles(jobs_df, top_n=12)
        countries = workforce_analytics.jobs_by_country(jobs_df, top_n=12)
        wm = workforce_analytics.work_model_distribution(jobs_df)
        pdf_bytes, saved_path = generate_pdf_report(
            report_title="Global Workforce Intelligence Report",
            subtitle="Cross-source summary of verified job postings, leading roles, geographies, and work arrangements.",
            filters={"Scope": "All Sources (Global)"},
            kpis=(
                ("Total Postings", f"{k['total_postings']:,}"),
                ("Unique Companies", f"{k['unique_companies']:,}"),
                ("ISO-2 Countries", str(k["unique_countries_iso2"])),
                ("Unique Roles", f"{k['unique_roles']:,}"),
            ),
            sections=[
                {
                    "heading": "Top Hiring Countries",
                    "chart": {
                        "title": "Top 10 Countries by Posting Count",
                        "labels": countries["country"].head(10).tolist(),
                        "values": countries["posting_count"].head(10).tolist(),
                        "color": "blue",
                    },
                    "table": countries,
                },
                {
                    "heading": "Most Advertised Job Roles",
                    "table": roles,
                },
                {
                    "heading": "Work Arrangement Split",
                    "summary": f"Work-model field coverage: {k['work_model_coverage_pct']:.1f}% of all postings.",
                    "table": wm,
                },
            ],
            sources_df=sources_df,
            limitations=common_limitations,
            save_filename=f"global_workforce_report_{stamp}.pdf",
        )

    elif report_type == "Country-Specific Report":
        sub = jobs_df.loc[jobs_df["country"] == selected_country]
        k = workforce_analytics.compute_workforce_kpis(sub)
        roles = workforce_analytics.top_job_roles(sub, top_n=12)
        comps = workforce_analytics.top_companies(sub, top_n=10)
        wm = workforce_analytics.work_model_distribution(sub)
        pdf_bytes, saved_path = generate_pdf_report(
            report_title=f"Workforce Intelligence — {selected_country}",
            subtitle=f"Country-level breakdown of hiring roles, employers, and work arrangements in {selected_country}.",
            filters={"Country": str(selected_country), "Source": "All Sources"},
            kpis=(
                ("Postings", f"{k['total_postings']:,}"),
                ("Companies", f"{k['unique_companies']:,}"),
                ("Unique Roles", f"{k['unique_roles']:,}"),
                ("Work-Model Cov.", f"{k['work_model_coverage_pct']:.1f}%"),
            ),
            sections=[
                {
                    "heading": f"Top Roles in {selected_country}",
                    "chart": {
                        "title": f"Top 10 Advertised Roles — {selected_country}",
                        "labels": roles["job_role"].head(10).tolist(),
                        "values": roles["posting_count"].head(10).tolist(),
                        "color": "teal",
                    },
                    "table": roles,
                },
                {"heading": "Top Hiring Employers", "table": comps},
                {"heading": "Work Arrangement Breakdown", "table": wm},
            ],
            sources_df=sources_df,
            limitations=common_limitations,
            save_filename=f"country_{selected_country.lower().replace(' ', '_')}_{stamp}.pdf",
        )

    elif report_type == "Skill Demand Report":
        top20 = skill_analytics.top_demanded_skills(skills_df, job_skills_df, jobs_df, top_n=20)
        tech10 = skill_analytics.top_demanded_skills(skills_df, job_skills_df, jobs_df, top_n=10, skill_type="technical")
        nt10 = skill_analytics.top_demanded_skills(skills_df, job_skills_df, jobs_df, top_n=10, skill_type="non_technical")
        annot = int(jobs_df["skills_required_raw"].notna().sum())
        pdf_bytes, saved_path = generate_pdf_report(
            report_title="Global Skill Demand Intelligence Report",
            subtitle="Observed technical and non-technical skill demand across skill-annotated job postings.",
            filters={"Denominator": f"{annot:,} skill-annotated postings", "Source": "NextGig-Rocks + O*NET 31.1"},
            kpis=(
                ("Unified Skills", f"{len(skills_df):,}"),
                ("Job-Skill Links", f"{len(job_skills_df):,}"),
                ("Annotated Jobs", f"{annot:,}"),
                ("Top Skill", str(top20.iloc[0]["skill_name"])[:18] if not top20.empty else "—"),
            ),
            sections=[
                {
                    "heading": "Top Technical Skills",
                    "chart": {
                        "title": "Top 10 Technical Skills by Mentions",
                        "labels": tech10["skill_name"].tolist(),
                        "values": tech10["mention_count"].tolist(),
                        "color": "blue",
                    },
                    "table": tech10,
                },
                {"heading": "Top Non-Technical / Soft Skills", "table": nt10},
                {"heading": "Top 20 Overall Demanded Skills", "table": top20, "max_rows": 20},
            ],
            sources_df=sources_df,
            limitations=common_limitations + [
                "HeadcountLabs public Parquet contains no skill text; share percentages use NextGig-Rocks skill-annotated postings only.",
                "Emerging-skill growth rates are not computed due to single-snapshot concentration (2026-06: 89.67%).",
            ],
            save_filename=f"skill_demand_report_{stamp}.pdf",
        )

    elif report_type == "Salary Intelligence Report":
        _, dmeta = salary_analytics.salary_distribution(salary_df, currency=selected_currency)
        st_dict = dmeta.get("stats") or {}
        r_sal, _ = salary_analytics.salary_by_job_role(jobs_df, salary_df, currency=selected_currency, min_sample_size=20, top_n=12)
        c_sal, _ = salary_analytics.salary_by_country(jobs_df, salary_df, currency=selected_currency, min_sample_size=20, top_n=10)
        pdf_bytes, saved_path = generate_pdf_report(
            report_title=f"Salary Intelligence Report ({selected_currency})",
            subtitle=f"Annualized single-currency compensation benchmarks strictly in {selected_currency} (no FX mixing).",
            filters={"Currency": selected_currency, "Period": "Annualized", "Outlier Bounds": str(dmeta.get("bounds_applied"))},
            kpis=(
                ("Valid Cohort", f"{st_dict.get('sample_size', 0):,}"),
                ("Median", f"{selected_currency} {st_dict.get('median', 0):,.0f}"),
                ("P25", f"{selected_currency} {st_dict.get('p25', 0):,.0f}"),
                ("P75", f"{selected_currency} {st_dict.get('p75', 0):,.0f}"),
            ),
            sections=[
                {
                    "heading": f"Top Roles by Sample Size ({selected_currency}/yr)",
                    "chart": {
                        "title": f"Median Annualized Salary by Role ({selected_currency})",
                        "labels": r_sal["job_role"].head(10).tolist() if not r_sal.empty else [],
                        "values": r_sal["median_annual"].head(10).tolist() if not r_sal.empty else [],
                        "color": "teal",
                    },
                    "table": r_sal,
                },
                {"heading": f"Country Comparison ({selected_currency}/yr)", "table": c_sal},
            ],
            sources_df=sources_df,
            limitations=common_limitations + [
                "No FX conversion is assumed; cross-currency figures are never pooled.",
                f"Unit-error outliers excluded for {selected_currency}: {dmeta.get('outliers_excluded', 0):,}.",
            ],
            save_filename=f"salary_report_{selected_currency.lower()}_{stamp}.pdf",
        )

    else:
        role_profiles = get_cached_role_profiles(min_postings=15)
        u_skills = [s.strip() for s in manual_skills_input.split(",") if s.strip()]
        u_profile = skill_gap.UserSkillProfile(technical_skills=u_skills)
        gap = skill_gap.analyze_skill_gap(u_profile, target_role_input, role_profiles, top_skills=20)
        roadmap = learning_priority.build_learning_roadmap(gap, role_profiles, skills_df, max_skills=12)
        if gap["status"] != "ok":
            st.error(gap["note"])
            st.stop()
        pdf_bytes, saved_path = generate_pdf_report(
            report_title=f"Personal Skill-Gap Report — {gap['resolved_role']}",
            subtitle="Evidence-based comparison of entered skills against real job-posting requirements and learning priorities.",
            filters={"Target Role": str(gap["resolved_role"]), "Entered Skills": ", ".join(u_profile.all_skill_names[:8])},
            kpis=(
                ("Weighted Coverage", f"{gap['weighted_coverage_pct']:.1f}%"),
                ("Exact Coverage", f"{gap['coverage_pct']:.1f}%"),
                ("Matched Skills", str(gap["matched_count"])),
                ("Missing Skills", str(gap["missing_count"])),
            ),
            sections=[
                {
                    "heading": "Prioritized Learning Roadmap",
                    "chart": {
                        "title": "Top Missing Skills by Priority Score (0-100)",
                        "labels": roadmap["skill_name"].head(10).tolist() if not roadmap.empty else [],
                        "values": roadmap["priority_score"].head(10).tolist() if not roadmap.empty else [],
                        "color": "blue",
                    },
                    "table": roadmap[["sequence_order", "skill_name", "priority_tier", "priority_score", "target_role_share_pct"]] if not roadmap.empty else pd.DataFrame(),
                },
                {"heading": "Matched Core Skills", "table": pd.DataFrame(gap["matched_skills"])},
                {"heading": "Missing Core Skills", "table": pd.DataFrame(gap["missing_skills"])},
            ],
            sources_df=sources_df,
            limitations=[
                "Skill coverage and priority scores measure posting overlap only — NOT probability of getting hired.",
                "No external course links or certifications are fabricated.",
            ],
            save_filename=f"personal_skill_gap_{stamp}.pdf",
        )

    st.success(f"PDF generated and saved to `{saved_path.name}` ({len(pdf_bytes) / 1024:.1f} KB).")
    st.download_button(
        label=f"Download {report_type} (PDF)",
        data=pdf_bytes,
        file_name=saved_path.name,
        mime="application/pdf",
        type="primary",
    )

if existing_pdfs:
    with st.expander(f"Previously Generated PDFs ({len(existing_pdfs)})"):
        for pdf_file in existing_pdfs[:10]:
            st.markdown(f"- `{pdf_file.name}` ({pdf_file.stat().st_size / 1024:.1f} KB)")
