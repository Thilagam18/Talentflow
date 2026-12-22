"""Module 5: Skill Gap Analyzer — compare candidate skills with real role benchmarks."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.recommendations import recommendation_explainer, skill_gap
from src.ui.components import render_empty_state, render_kpi_row, render_page_header
from src.ui.data_service import (
    PLOTLY_CONFIG,
    get_cached_onet_profiles,
    get_cached_recognized_skills,
    get_cached_role_profiles,
    load_jobs,
)

render_page_header(
    eyebrow="Module 05 · Guidance",
    title="Skill Gap Analyzer",
    subtitle=(
        "Enter your current skills, pick a target role backed by real job postings "
        "or O*NET 31.1 competencies, and diagnose exact matched vs. missing skills."
    ),
    status_label="Interactive Engine",
    status_variant="info",
)

jobs_df = load_jobs()
recognized_names, recognized_keys = get_cached_recognized_skills(top_n=600)
if not recognized_names:
    render_empty_state(
        "Skill Taxonomy Unavailable",
        "Could not load normalized skills from SQLite. Run `python prepare_dataset.py` first.",
    )
    st.stop()

with st.expander("Configure Your Skill Profile", expanded=True):
    source_mode = st.radio(
        "Benchmark Source",
        ["Job Postings (NextGig-Rocks)", "O*NET 31.1 Occupations"],
        horizontal=True,
    )
    if source_mode == "Job Postings (NextGig-Rocks)":
        country_opts = ["Global (All Countries)"] + sorted(
            jobs_df.loc[
                jobs_df["country_iso2"].notna() & jobs_df["skills_required_raw"].notna(),
                "country",
            ]
            .dropna()
            .unique()
            .tolist()
        )
        sel_country = st.selectbox("Optional Country Filter", country_opts)
        country_arg = None if sel_country == "Global (All Countries)" else sel_country
        role_profiles = get_cached_role_profiles(min_postings=15 if country_arg is None else 8, country=country_arg)
    else:
        country_arg = None
        role_profiles = get_cached_onet_profiles()

    if not role_profiles:
        render_empty_state("No Role Profiles Available", "Try widening the country filter or switching benchmark source.")
        st.stop()

    role_names = sorted(role_profiles.keys())
    default_role_idx = (
        role_names.index("Data Analyst")
        if "Data Analyst" in role_names
        else (role_names.index("Software Engineer") if "Software Engineer" in role_names else 0)
    )

    c1, c2 = st.columns(2, gap="medium")
    prev_profile = st.session_state.get("user_profile")
    default_tech = (
        [s for s in prev_profile.technical_skills if s in recognized_names]
        if isinstance(prev_profile, skill_gap.UserSkillProfile)
        else [s for s in ("Python", "SQL", "Microsoft Excel") if s in recognized_names]
    )
    sel_skills = c1.multiselect(
        "Select Recognized Skills",
        options=recognized_names,
        default=default_tech,
    )
    manual_skills_str = c2.text_input(
        "Add Additional Skills Manually (comma-separated)",
        placeholder="e.g., Data Analysis, Communication, Docker",
    )

    p1, p2, p3 = st.columns(3, gap="medium")
    exp_level = p1.selectbox(
        "Experience Level",
        ["Entry", "Mid", "Senior", "Lead", "Intern", "Unspecified"],
        index=0,
    )
    target_role = p2.selectbox("Target Role", role_names, index=default_role_idx)
    compare_roles = p3.multiselect(
        "Compare Against Additional Roles",
        options=role_names,
        default=[r for r in ("Software Engineer", "Data Engineer") if r in role_names and r != target_role][:2],
    )

manual_list = [s.strip() for s in manual_skills_str.split(",") if s.strip()]
profile = skill_gap.UserSkillProfile(
    technical_skills=sel_skills + manual_list,
    non_technical_skills=[],
    experience_level=None if exp_level == "Unspecified" else exp_level,
    preferred_country=country_arg,
    preferred_role_or_domain=target_role,
)

# Persist for Modules 6 & 7
st.session_state["user_profile"] = profile
st.session_state["target_role"] = target_role
st.session_state["benchmark_source"] = source_mode

# Optional account persistence for registered signed-in users
_cur_user = st.session_state.get("auth_user")
if isinstance(_cur_user, dict) and not _cur_user.get("is_guest") and _cur_user.get("user_id") is not None:
    if st.button("Save Skill Profile to My Account", type="secondary"):
        from src.auth.auth_ui import get_auth_manager

        saved_ok = get_auth_manager().save_user_preferences(
            int(_cur_user["user_id"]),
            skills=profile.all_skill_names,
            target_role=target_role,
            experience_lvl=profile.experience_level,
        )
        if saved_ok:
            _cur_user["saved_skills"] = profile.all_skill_names
            _cur_user["target_role"] = target_role
            _cur_user["experience_lvl"] = profile.experience_level
            st.success("Profile saved to your account and will reload on your next sign-in.")
        else:
            st.error("Could not save profile preferences right now.")

if not profile.all_skill_names:
    render_empty_state(
        "Enter at Least One Skill",
        "Select skills from the dataset or enter them manually above to analyze your skill gap.",
    )
    st.stop()

gap = skill_gap.analyze_skill_gap(
    profile,
    target_role,
    role_profiles,
    recognized_skill_keys=recognized_keys if source_mode == "Job Postings (NextGig-Rocks)" else None,
    top_skills=20,
)
st.session_state["last_gap_result"] = gap

if gap["status"] != "ok":
    st.warning(gap["note"])
    st.stop()

render_kpi_row(
    (
        ("Weighted Coverage", f"{gap['weighted_coverage_pct']:.1f}%", "NOT hiring probability"),
        ("Exact Coverage", f"{gap['coverage_pct']:.1f}%", f"{gap['matched_count']} / {gap['total_role_skills_evaluated']} role skills"),
        ("Matched Skills", str(gap["matched_count"]), "Verified in profile"),
        ("Missing Skills", str(gap["missing_count"]), "Prioritize in Module 6"),
    )
)

if gap["unrecognized_user_skills"]:
    st.info(
        "Entered skill(s) not found verbatim in the dataset vocabulary "
        f"(excluded from match inflation): **{', '.join(gap['unrecognized_user_skills'])}**"
    )

col_g, col_b = st.columns([0.9, 1.3], gap="medium")
with col_g:
    st.plotly_chart(
        recommendation_explainer.plot_skill_coverage_gauge(
            gap["weighted_coverage_pct"],
            gap["resolved_role"],
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
    )
with col_b:
    st.plotly_chart(
        recommendation_explainer.plot_matched_vs_missing_skills(gap),
        width="stretch",
        config=PLOTLY_CONFIG,
    )

t_match, t_miss, t_cmp = st.tabs(["Matched Skills", "Missing Skills", "Multi-Role Comparison"])
with t_match:
    if gap["matched_skills"]:
        st.dataframe(pd.DataFrame(gap["matched_skills"]), width="stretch", hide_index=True)
    else:
        st.info("No overlapping core skills matched for this target role yet.")
with t_miss:
    if gap["missing_skills"]:
        st.dataframe(pd.DataFrame(gap["missing_skills"]), width="stretch", hide_index=True)
    else:
        st.success("All evaluated core skills for this role are already covered in your profile!")
with t_cmp:
    roles_to_compare = [target_role] + [r for r in compare_roles if r != target_role]
    if len(roles_to_compare) >= 2:
        cmp_df = skill_gap.compare_skill_gaps_across_roles(profile, roles_to_compare, role_profiles)
        st.plotly_chart(
            recommendation_explainer.plot_role_gap_comparison(cmp_df),
            width="stretch",
        config=PLOTLY_CONFIG,
        )
        st.dataframe(cmp_df, width="stretch", hide_index=True)
    else:
        st.info("Add at least one comparison role above to view side-by-side skill gaps.")

st.caption(gap["score_disclaimer"])
