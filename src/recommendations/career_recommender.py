"""Explainable content-based career recommendation engine for TalentFlow AI.

Combines:
- Demand-weighted skill overlap score
- TF-IDF cosine similarity over canonicalized skill sets
- Log-normalized job-market demand (posting count)
- Observed experience-level compatibility (when available in dataset)

Compatibility scores (0–100) are heuristic alignment indicators and are NEVER
presented as hiring probabilities.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.recommendations.skill_gap import UserSkillProfile


def _experience_fit(
    user_exp: Optional[str],
    role_exp_dist: Dict[str, float],
) -> Optional[float]:
    """Return observed share of role postings matching user experience, or None."""
    if not user_exp or not role_exp_dist:
        return None
    key = user_exp.strip().lower()
    if key in role_exp_dist:
        return float(role_exp_dist[key])
    # Alias matching (e.g. 'entry' vs 'junior')
    aliases = {
        "entry": ("entry", "junior", "intern"),
        "junior": ("junior", "entry"),
        "mid": ("mid", "mid-level", "intermediate"),
        "senior": ("senior", "lead", "staff", "principal"),
        "lead": ("lead", "senior", "staff"),
    }
    for candidate in aliases.get(key, (key,)):
        if candidate in role_exp_dist:
            return float(role_exp_dist[candidate])
    return 0.0


def recommend_careers(
    profile: UserSkillProfile,
    role_profiles: Dict[str, Dict[str, object]],
    *,
    top_n: int = 5,
    domain_keyword: Optional[str] = None,
) -> pd.DataFrame:
    """Rank top suitable career roles with transparent component scores."""
    user_map = profile.normalized_skill_map()
    if not user_map or not role_profiles:
        return pd.DataFrame(
            columns=[
                "rank",
                "role_name",
                "compatibility_score",
                "weighted_overlap_pct",
                "skill_similarity_pct",
                "market_demand_score",
                "experience_fit_pct",
                "posting_count",
                "matched_skills",
                "missing_skills",
                "matched_count",
                "missing_count",
                "score_label",
            ]
        )

    user_keys = set(user_map.keys())
    candidate_roles: List[Dict[str, object]] = list(role_profiles.values())

    # Optional soft domain filtering only if matches exist
    domain_filter = domain_keyword or profile.preferred_role_or_domain
    if domain_filter and domain_filter.strip():
        tok = domain_filter.strip().lower()
        filtered = [r for r in candidate_roles if tok in str(r["role_name"]).lower()]
        if filtered:
            candidate_roles = filtered

    # Build TF-IDF space across candidate roles + user skill bag
    # Represent each skill_key as a single atomic token by replacing spaces with underscores
    def _encode_tokens(keys: List[str]) -> str:
        return " ".join(k.replace(" ", "__") for k in keys)

    role_docs = [
        _encode_tokens([str(s["skill_key"]) for s in r["skills"]])
        for r in candidate_roles
    ]
    user_doc = _encode_tokens(sorted(user_keys))

    vectorizer = TfidfVectorizer(token_pattern=r"[^\s]+")
    role_matrix = vectorizer.fit_transform(role_docs)
    user_vec = vectorizer.transform([user_doc])
    cos_sims = cosine_similarity(user_vec, role_matrix).ravel()

    max_log_demand = max(
        (math.log1p(int(r.get("posting_count", 0))) for r in candidate_roles),
        default=1.0,
    )
    if max_log_demand <= 0:
        max_log_demand = 1.0

    rows: List[Dict[str, object]] = []
    for role, sim in zip(candidate_roles, cos_sims):
        rskills = list(role["skills"])
        if not rskills:
            continue

        total_w = sum(float(s.get("share_pct", 0.0)) or 1.0 for s in rskills)
        matched = [s for s in rskills if str(s["skill_key"]) in user_keys]
        missing = [s for s in rskills if str(s["skill_key"]) not in user_keys]
        matched_w = sum(float(s.get("share_pct", 0.0)) or 1.0 for s in matched)

        overlap = (matched_w / total_w) if total_w > 0 else 0.0
        posting_cnt = int(role.get("posting_count", 0))
        demand_norm = math.log1p(posting_cnt) / max_log_demand
        exp_fit = _experience_fit(
            profile.experience_level,
            dict(role.get("experience_distribution", {})),
        )

        # Transparent documented weighting (re-normalized if experience is absent)
        if exp_fit is not None:
            raw_score = (
                0.45 * overlap
                + 0.30 * float(sim)
                + 0.15 * demand_norm
                + 0.10 * exp_fit
            )
        else:
            raw_score = (
                0.50 * overlap
                + 0.33 * float(sim)
                + 0.17 * demand_norm
            )

        compatibility = round(float(np.clip(raw_score * 100.0, 0.0, 100.0)), 1)
        rows.append(
            {
                "role_name": str(role["role_name"]),
                "compatibility_score": compatibility,
                "weighted_overlap_pct": round(overlap * 100.0, 1),
                "skill_similarity_pct": round(float(sim) * 100.0, 1),
                "market_demand_score": round(demand_norm * 100.0, 1),
                "experience_fit_pct": round(exp_fit * 100.0, 1) if exp_fit is not None else None,
                "posting_count": posting_cnt,
                "matched_skills": [s["skill_name"] for s in matched],
                "missing_skills": [s["skill_name"] for s in missing],
                "matched_count": len(matched),
                "missing_count": len(missing),
                "score_label": "Compatibility Score (0-100, NOT hiring probability)",
            }
        )

    if not rows:
        return pd.DataFrame()

    df = (
        pd.DataFrame(rows)
        .sort_values(["compatibility_score", "posting_count"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )
    df.insert(0, "rank", range(1, len(df) + 1))
    return df
