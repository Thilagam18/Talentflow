"""Demonstrate TalentFlow AI recommendations across 3 distinct real user profiles.

Usage (Windows PowerShell):
    .venv\\Scripts\\python.exe scripts\\run_recommendations.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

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


def main() -> None:
    proc = config.PROCESSED_DATA_DIR
    jobs = pd.read_parquet(proc / "jobs.parquet")
    js = pd.read_parquet(proc / "job_skills.parquet")
    skills = pd.read_parquet(proc / "skills.parquet")

    role_profiles = skill_gap.build_role_skill_profiles(
        jobs, js, skills, min_postings=15, max_skills_per_role=20
    )
    recognized_keys = set(skills["skill_key"].dropna().astype(str).unique())

    demo_cases = [
        (
            "Data & AI Aspiring Analyst",
            skill_gap.UserSkillProfile(
                technical_skills=["Python", "SQL", "Microsoft Excel", "Data Analysis"],
                non_technical_skills=["Communication", "Problem Solving"],
                experience_level="Entry",
            ),
            "Data Analyst",
        ),
        (
            "Senior Software Engineer",
            skill_gap.UserSkillProfile(
                technical_skills=[
                    "Python", "Java", "SQL", "Amazon Web Services",
                    "Docker", "Kubernetes", "CI/CD", "Git",
                ],
                non_technical_skills=["Team Collaboration", "Problem Solving"],
                experience_level="Senior",
            ),
            "Software Engineer",
        ),
        (
            "Retail & Operations Associate",
            skill_gap.UserSkillProfile(
                technical_skills=["Point of Sale (POS)"],
                non_technical_skills=["Customer Service", "Communication", "Teamwork", "Cash Handling"],
                experience_level="Entry",
            ),
            "Customer Service Representative",
        ),
    ]

    output = {
        "total_role_profiles_built": len(role_profiles),
        "profiles": [],
    }
    for label, profile, goal_role in demo_cases:
        gap = skill_gap.analyze_skill_gap(
            profile, goal_role, role_profiles, recognized_skill_keys=recognized_keys
        )
        recs = career_recommender.recommend_careers(profile, role_profiles, top_n=5)
        roadmap = learning_priority.build_learning_roadmap(
            gap, role_profiles, skills, max_skills=8
        )
        output["profiles"].append(
            {
                "profile_name": label,
                "goal_role": goal_role,
                "resolved_role": gap.get("resolved_role"),
                "posting_count": gap.get("posting_count"),
                "coverage_pct": gap.get("coverage_pct"),
                "weighted_coverage_pct": gap.get("weighted_coverage_pct"),
                "matched_count": gap.get("matched_count"),
                "missing_count": gap.get("missing_count"),
                "top_5_recommendations": recs[
                    ["rank", "role_name", "compatibility_score", "weighted_overlap_pct", "skill_similarity_pct", "posting_count", "matched_count", "missing_count"]
                ].to_dict(orient="records"),
                "top_explanation": recommendation_explainer.explain_all_recommendations(recs)[:1],
                "learning_roadmap_tiers": learning_priority.summarize_roadmap_tiers(roadmap),
                "top_5_learning_sequence": roadmap[
                    ["sequence_order", "skill_name", "priority_tier", "priority_score", "rationale"]
                ].head(5).to_dict(orient="records"),
            }
        )

    out_path = config.BASE_DIR / "reports" / "recommendations_demo_summary.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
