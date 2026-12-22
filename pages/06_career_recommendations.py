"""Module 6: Career Recommendations & Personalized Learning Roadmap."""

from __future__ import annotations

import streamlit as st

from src.recommendations import (
    career_recommender,
    learning_priority,
    recommendation_explainer,
    skill_gap,
)
from src.ui.components import render_empty_state, render_kpi_row, render_page_header
from src.ui.data_service import (
    PLOTLY_CONFIG,
    get_cached_recognized_skills,
    get_cached_role_profiles,
    load_skills,
)

render_page_header(
    eyebrow="Module 06 · Guidance",
    title="Career Recommendations",
    subtitle=(
        "Content-based career matching grounded in TF-IDF skill similarity, "
        "demand-weighted overlap, market posting volume, and experience fit."
    ),
    status_label="Explainable AI",
    status_variant="info",
)

role_profiles = get_cached_role_profiles(min_postings=15)
skills_df = load_skills()
recognized_names, _ = get_cached_recognized_skills(top_n=600)

if not role_profiles:
    render_empty_state(
        "Role Profiles Unavailable",
        "Could not build job-role profiles from SQLite. Run `python prepare_dataset.py` first.",
    )
    st.stop()

# Carry over profile from Module 5 if present, or allow inline entry
saved_profile = st.session_state.get("user_profile")
with st.expander("Your Skills & Preferences (Synced with Module 5)", expanded=saved_profile is None):
    c1, c2 = st.columns(2, gap="medium")
    default_sel = (
        [s for s in saved_profile.all_skill_names if s in recognized_names]
        if isinstance(saved_profile, skill_gap.UserSkillProfile)
        else [s for s in ("Python", "SQL", "Microsoft Excel", "Communication") if s in recognized_names]
    )
    picked_skills = c1.multiselect("Current Skills", options=recognized_names, default=default_sel)
    manual_extra = c2.text_input("Extra Skills (comma-separated)", placeholder="e.g., Data Analysis, Docker")
    c3, c4, c5 = st.columns(3)
    exp_in = c3.selectbox("Experience Level", ["Entry", "Mid", "Senior", "Lead", "Intern", "Unspecified"], index=0)
    domain_kw = c4.text_input("Optional Domain Keyword", placeholder="e.g., engineer, analyst, nurse")
    top_n = c5.slider("Top Roles to Recommend", min_value=3, max_value=10, value=5)

profile = skill_gap.UserSkillProfile(
    technical_skills=picked_skills + [s.strip() for s in manual_extra.split(",") if s.strip()],
    experience_level=None if exp_in == "Unspecified" else exp_in,
    preferred_role_or_domain=domain_kw.strip() or None,
)
st.session_state["user_profile"] = profile

if not profile.all_skill_names:
    render_empty_state(
        "No Skills Entered",
        "Add one or more skills above (or configure them in Module 5) to generate career recommendations.",
    )
    st.stop()

recs_df = career_recommender.recommend_careers(
    profile,
    role_profiles,
    top_n=top_n,
    domain_keyword=domain_kw.strip() or None,
)
st.session_state["last_recs_df"] = recs_df

if recs_df.empty:
    render_empty_state("No Matching Career Roles", "Try clearing the domain keyword or adding recognized skills.")
    st.stop()

top_row = recs_df.iloc[0]
render_kpi_row(
    (
        ("Top Recommended Role", str(top_row["role_name"])[:24], f"Postings: {int(top_row['posting_count']):,}"),
        ("Top Compatibility", f"{top_row['compatibility_score']:.1f} / 100", "NOT hiring probability"),
        ("Role Profiles Scanned", f"{len(role_profiles):,}", "≥15 annotated postings"),
        ("Skills Evaluated", str(len(profile.all_skill_names)), "Normalized & deduplicated"),
    )
)
st.caption(
    "Compatibility Score combines demand-weighted skill overlap, TF-IDF cosine similarity, "
    "log-normalized posting volume, and experience-level fit. It is a heuristic match score — "
    "**not** a probability of being hired."
)

st.plotly_chart(
    recommendation_explainer.plot_career_compatibility(recs_df),
    width="stretch",
    config=PLOTLY_CONFIG,
)

st.subheader("Why These Roles Were Recommended")
explanations = recommendation_explainer.explain_all_recommendations(recs_df)
for row_dict, explanation in zip(recs_df.to_dict(orient="records"), explanations):
    with st.container(border=True):
        st.markdown(f"#### #{row_dict['rank']} · {row_dict['role_name']} — `{row_dict['compatibility_score']}/100`")
        st.markdown(explanation)
        st.caption(
            f"Overlap: {row_dict['weighted_overlap_pct']}% · Similarity: {row_dict['skill_similarity_pct']}% · "
            f"Demand Score: {row_dict['market_demand_score']} · Postings: {row_dict['posting_count']:,}"
        )

st.markdown("---")
st.subheader("Personalized Learning Roadmap")
roadmap_role = st.selectbox(
    "Generate learning priority sequence for role:",
    options=recs_df["role_name"].tolist(),
    index=0,
)
gap_for_role = skill_gap.analyze_skill_gap(profile, roadmap_role, role_profiles, top_skills=20)
roadmap_df = learning_priority.build_learning_roadmap(gap_for_role, role_profiles, skills_df, max_skills=12)
st.session_state["last_roadmap_df"] = roadmap_df

if roadmap_df.empty:
    st.success(f"All evaluated core skills for **{roadmap_role}** are already present in your profile!")
else:
    st.plotly_chart(
        recommendation_explainer.plot_learning_roadmap(roadmap_df),
        width="stretch",
    config=PLOTLY_CONFIG,
    )
    tiers = learning_priority.summarize_roadmap_tiers(roadmap_df)
    tc1, tc2, tc3 = st.columns(3, gap="medium")
    tc1.error(f"**High Priority ({len(tiers['High Priority'])})**\n\n" + (", ".join(tiers["High Priority"]) or "None"))
    tc2.warning(f"**Medium Priority ({len(tiers['Medium Priority'])})**\n\n" + (", ".join(tiers["Medium Priority"]) or "None"))
    tc3.info(f"**Additional ({len(tiers['Additional Recommended'])})**\n\n" + (", ".join(tiers["Additional Recommended"]) or "None"))

    st.dataframe(roadmap_df, width="stretch", hide_index=True)
    st.caption("No external course links or certifications are fabricated; priorities reflect observed market frequency and O*NET 31.1 flags only.")
