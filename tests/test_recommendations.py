"""Validation tests for TalentFlow AI skill-gap & career recommendation engine."""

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
from src.recommendations import (  # noqa: E402
    career_recommender,
    learning_priority,
    recommendation_explainer,
    skill_gap,
)

PROC = config.PROCESSED_DATA_DIR


@pytest.fixture(scope="module")
def rec_bundle() -> dict[str, object]:
    required = ["jobs", "job_skills", "skills", "occupations", "occupation_skills"]
    if any(not (PROC / f"{n}.parquet").exists() for n in required):
        pytest.skip("Processed parquet files missing.")
    jobs = pd.read_parquet(PROC / "jobs.parquet")
    js = pd.read_parquet(PROC / "job_skills.parquet")
    skills = pd.read_parquet(PROC / "skills.parquet")
    occs = pd.read_parquet(PROC / "occupations.parquet")
    occ_skills = pd.read_parquet(PROC / "occupation_skills.parquet")

    role_profiles = skill_gap.build_role_skill_profiles(
        jobs, js, skills, min_postings=15, max_skills_per_role=20
    )
    recognized_keys = set(skills["skill_key"].dropna().astype(str).unique())
    return {
        "jobs": jobs,
        "skills": skills,
        "occs": occs,
        "occ_skills": occ_skills,
        "role_profiles": role_profiles,
        "recognized_keys": recognized_keys,
    }


def test_duplicate_and_empty_user_skill_handling(rec_bundle: dict[str, object]) -> None:
    profile = skill_gap.UserSkillProfile(
        technical_skills=["python", "Python", "PYTHON3", "sql", "SQL", "   ", ""],
        non_technical_skills=["communication", "Communication", "zz_nonexistent_skill_999"],
        experience_level="Mid",
    )
    norm_map = profile.normalized_skill_map()
    assert len(norm_map) == 4  # python, sql, communication, zz_nonexistent_skill_999
    assert "python" in norm_map and "sql" in norm_map

    empty_profile = skill_gap.UserSkillProfile()
    assert career_recommender.recommend_careers(empty_profile, rec_bundle["role_profiles"]).empty

    bad_gap = skill_gap.analyze_skill_gap(
        profile, "nonexistent_role_xyz", rec_bundle["role_profiles"]
    )
    assert bad_gap["status"] == "role_not_found"


def test_skill_gap_accuracy_and_multi_role_comparison(rec_bundle: dict[str, object]) -> None:
    role_profiles = rec_bundle["role_profiles"]
    assert len(role_profiles) >= 20

    profile = skill_gap.UserSkillProfile(
        technical_skills=["Python", "SQL", "Data Analysis", "Microsoft Excel"],
        non_technical_skills=["Communication", "Problem Solving", "FakeSkillXYZ"],
        experience_level="Entry",
    )
    gap = skill_gap.analyze_skill_gap(
        profile,
        "Data Analyst",
        role_profiles,
        recognized_skill_keys=rec_bundle["recognized_keys"],
    )
    assert gap["status"] == "ok"
    assert gap["matched_count"] + gap["missing_count"] == gap["total_role_skills_evaluated"]
    assert 0.0 <= gap["coverage_pct"] <= 100.0
    assert 0.0 <= gap["weighted_coverage_pct"] <= 100.0
    assert "Fakeskillxyz" in gap["unrecognized_user_skills"] or "FakeSkillXYZ" in gap["unrecognized_user_skills"]
    assert "not probability" in gap["score_disclaimer"].lower()

    # Verify no duplicate keys inside matched/missing
    matched_keys = [s["skill_key"] for s in gap["matched_skills"]]
    missing_keys = [s["skill_key"] for s in gap["missing_skills"]]
    assert set(matched_keys).isdisjoint(set(missing_keys))

    comp = skill_gap.compare_skill_gaps_across_roles(
        profile,
        ["Data Analyst", "Software Engineer", "Data Engineer"],
        role_profiles,
    )
    assert not comp.empty
    assert comp["weighted_coverage_pct"].is_monotonic_decreasing


def test_career_recommender_ranking_and_explainability(rec_bundle: dict[str, object]) -> None:
    role_profiles = rec_bundle["role_profiles"]

    swe_profile = skill_gap.UserSkillProfile(
        technical_skills=["Python", "Java", "SQL", "Amazon Web Services", "Docker", "Kubernetes", "CI/CD", "Git"],
        non_technical_skills=["Problem Solving", "Team Collaboration"],
        experience_level="Senior",
    )
    recs = career_recommender.recommend_careers(swe_profile, role_profiles, top_n=5)
    assert len(recs) == 5
    assert list(recs["rank"]) == [1, 2, 3, 4, 5]
    assert recs["compatibility_score"].is_monotonic_decreasing
    assert ((recs["compatibility_score"] >= 0) & (recs["compatibility_score"] <= 100)).all()
    assert all("NOT hiring probability" in s for s in recs["score_label"])

    # Software/Data roles should rank ahead of unrelated retail/healthcare roles
    top_roles_lower = [r.lower() for r in recs["role_name"]]
    assert any(tok in " ".join(top_roles_lower) for tok in ("software", "engineer", "developer", "data"))

    explanations = recommendation_explainer.explain_all_recommendations(recs)
    assert len(explanations) == 5
    assert all("not a hiring probability" in e.lower() for e in explanations)


def test_learning_roadmap_and_plotly_charts(rec_bundle: dict[str, object]) -> None:
    role_profiles = rec_bundle["role_profiles"]
    skills_df = rec_bundle["skills"]

    learner = skill_gap.UserSkillProfile(
        technical_skills=["Python", "SQL"],
        non_technical_skills=["Communication"],
        experience_level="Entry",
    )
    gap = skill_gap.analyze_skill_gap(learner, "Data Engineer", role_profiles)
    assert gap["status"] == "ok"

    roadmap = learning_priority.build_learning_roadmap(gap, role_profiles, skills_df, max_skills=10)
    assert not roadmap.empty
    assert list(roadmap["sequence_order"]) == list(range(1, len(roadmap) + 1))
    assert roadmap["priority_score"].is_monotonic_decreasing
    tiers = learning_priority.summarize_roadmap_tiers(roadmap)
    assert sum(len(v) for v in tiers.values()) == len(roadmap)

    recs = career_recommender.recommend_careers(learner, role_profiles, top_n=5)
    comp = skill_gap.compare_skill_gaps_across_roles(
        learner, ["Data Engineer", "Data Analyst", "Software Engineer"], role_profiles
    )

    assert isinstance(recommendation_explainer.plot_skill_coverage_gauge(gap["weighted_coverage_pct"], gap["resolved_role"]), go.Figure)
    assert isinstance(recommendation_explainer.plot_matched_vs_missing_skills(gap), go.Figure)
    assert isinstance(recommendation_explainer.plot_career_compatibility(recs), go.Figure)
    assert isinstance(recommendation_explainer.plot_role_gap_comparison(comp), go.Figure)
    assert isinstance(recommendation_explainer.plot_learning_roadmap(roadmap), go.Figure)


def test_onet_profile_builder(rec_bundle: dict[str, object]) -> None:
    onet_profiles = skill_gap.build_onet_role_profiles(
        rec_bundle["occs"], rec_bundle["occ_skills"], max_skills_per_role=15
    )
    assert len(onet_profiles) >= 900
    profile = skill_gap.UserSkillProfile(technical_skills=["Python", "SQL", "Microsoft Excel"])
    recs = career_recommender.recommend_careers(profile, onet_profiles, top_n=5)
    assert len(recs) == 5
