"""User skill profile management and dataset-grounded skill gap analysis.

Reuses Task 2's `clean_skill_token` and `skill_key` normalization to ensure
consistent, duplicate-free matching against actual processed job-posting and
O*NET 31.1 skill requirements. Never invents skills or requirements.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

from src.preprocessing.skill_normalizer import clean_skill_token, skill_key


@dataclass
class UserSkillProfile:
    """Normalized representation of a user's current skills and preferences."""

    technical_skills: List[str] = field(default_factory=list)
    non_technical_skills: List[str] = field(default_factory=list)
    experience_level: Optional[str] = None
    preferred_country: Optional[str] = None
    preferred_role_or_domain: Optional[str] = None

    def normalized_skill_map(self) -> Dict[str, str]:
        """Return deduplicated `{skill_key: display_name}` across all entered skills."""
        result: Dict[str, str] = {}
        for raw in [*self.technical_skills, *self.non_technical_skills]:
            if not isinstance(raw, str):
                continue
            cleaned = clean_skill_token(raw)
            if not cleaned:
                continue
            sk = skill_key(cleaned)
            if sk not in result:
                result[sk] = cleaned
        return result

    @property
    def all_skill_keys(self) -> Set[str]:
        return set(self.normalized_skill_map().keys())

    @property
    def all_skill_names(self) -> List[str]:
        return list(self.normalized_skill_map().values())


def get_recognized_skills(
    skills_df: pd.DataFrame,
    *,
    min_mentions: int = 1,
    top_n: Optional[int] = 500,
) -> List[str]:
    """Return canonical skill names observed in the dataset for UI selection."""
    if skills_df.empty or "skill_name" not in skills_df.columns:
        return []
    df = skills_df.copy()
    if "mention_count" in df.columns:
        df = df.loc[df["mention_count"] >= min_mentions].sort_values("mention_count", ascending=False)
    seen: Set[str] = set()
    names: List[str] = []
    for raw in df["skill_name"].dropna().astype(str):
        cleaned = clean_skill_token(raw)
        if not cleaned:
            continue
        sk = skill_key(cleaned)
        if sk not in seen:
            seen.add(sk)
            names.append(cleaned)
            if top_n is not None and len(names) >= top_n:
                break
    return names


def build_role_skill_profiles(
    jobs_df: pd.DataFrame,
    job_skills_df: pd.DataFrame,
    skills_df: pd.DataFrame,
    *,
    min_postings: int = 15,
    country: Optional[str] = None,
    max_skills_per_role: int = 25,
) -> Dict[str, Dict[str, object]]:
    """Build real demand-weighted skill profiles per normalized job role.

    Folds skill keys case-insensitively so casing variants (e.g.,
    `'Customer Service'` vs. `'Customer service'`) are merged accurately.
    """
    if jobs_df.empty or job_skills_df.empty or skills_df.empty:
        return {}

    jobs_sub = jobs_df.loc[jobs_df["normalized_title"].notna()].copy()
    if "skills_required_raw" in jobs_sub.columns:
        jobs_sub = jobs_sub.loc[jobs_sub["skills_required_raw"].notna()]
    if country is not None and country.strip():
        jobs_sub = jobs_sub.loc[
            jobs_sub["country"].fillna("").str.lower() == country.strip().lower()
        ]
    if jobs_sub.empty:
        return {}

    # Canonical case-folded skill lookup
    skills_lut = skills_df[["skill_id", "skill_name", "skill_key"]].copy()
    if "in_onet" in skills_df.columns:
        skills_lut["in_onet"] = skills_df["in_onet"].fillna(0).astype(int)
    else:
        skills_lut["in_onet"] = 0
    if "is_hot_technology" in skills_df.columns:
        skills_lut["is_hot_technology"] = skills_df["is_hot_technology"].fillna(0).astype(int)
    else:
        skills_lut["is_hot_technology"] = 0

    # Pick most frequent display label per case-folded key
    if "mention_count" in skills_df.columns:
        skills_lut["mc"] = skills_df["mention_count"].fillna(0)
        display_map = (
            skills_lut.sort_values("mc", ascending=False)
            .drop_duplicates("skill_key")
            .set_index("skill_key")["skill_name"]
            .to_dict()
        )
    else:
        display_map = (
            skills_lut.drop_duplicates("skill_key")
            .set_index("skill_key")["skill_name"]
            .to_dict()
        )

    keep_job_cols = ["job_id", "normalized_title"]
    if "experience_level" in jobs_sub.columns:
        keep_job_cols.append("experience_level")

    # Role totals (skill-annotated postings)
    role_counts = jobs_sub["normalized_title"].str.strip().value_counts()
    eligible_roles = role_counts[role_counts >= min_postings]
    if eligible_roles.empty:
        return {}

    jobs_elig = jobs_sub.loc[
        jobs_sub["normalized_title"].str.strip().isin(eligible_roles.index),
        keep_job_cols,
    ].copy()
    jobs_elig["role_name"] = jobs_elig["normalized_title"].str.strip()

    # Precompute experience distributions per role
    exp_by_role: Dict[str, Dict[str, float]] = {}
    if "experience_level" in jobs_elig.columns:
        for role_name, grp in jobs_elig.groupby("role_name"):
            exp_vals = grp["experience_level"].dropna().astype(str).str.strip()
            exp_vals = exp_vals[exp_vals != ""]
            if not exp_vals.empty:
                vc = exp_vals.value_counts(normalize=True)
                exp_by_role[str(role_name)] = {
                    str(k).lower(): round(float(v), 4) for k, v in vc.items()
                }

    merged = (
        job_skills_df[["job_id", "skill_id"]]
        .merge(jobs_elig[["job_id", "role_name"]], on="job_id", how="inner")
        .merge(skills_lut[["skill_id", "skill_key"]], on="skill_id", how="inner")
        .drop_duplicates(subset=["job_id", "skill_key"])
    )
    if merged.empty:
        return {}

    # Aggregate unique postings mentioning each skill per role
    role_skill_counts = (
        merged.groupby(["role_name", "skill_key"])
        .size()
        .reset_index(name="posting_mentions")
    )

    profiles: Dict[str, Dict[str, object]] = {}
    for role_name, grp in role_skill_counts.groupby("role_name"):
        role_total = int(eligible_roles[role_name])
        top = grp.sort_values("posting_mentions", ascending=False).head(max_skills_per_role)
        skills_list = []
        for row in top.itertuples(index=False):
            sk = str(row.skill_key)
            mentions = int(row.posting_mentions)
            share_pct = round((mentions / role_total) * 100, 2)
            skills_list.append(
                {
                    "skill_key": sk,
                    "skill_name": str(display_map.get(sk, sk.title())),
                    "posting_mentions": mentions,
                    "share_pct": share_pct,
                }
            )
        profiles[str(role_name)] = {
            "role_name": str(role_name),
            "source_type": "job_postings",
            "posting_count": role_total,
            "country_filter": country,
            "experience_distribution": exp_by_role.get(str(role_name), {}),
            "skills": skills_list,
        }
    return profiles


def build_onet_role_profiles(
    occupations_df: pd.DataFrame,
    occupation_skills_df: pd.DataFrame,
    *,
    max_skills_per_role: int = 25,
) -> Dict[str, Dict[str, object]]:
    """Build complementary occupation profiles from O*NET 31.1 importance ratings."""
    if occupations_df.empty or occupation_skills_df.empty:
        return {}
    occ_title = dict(zip(occupations_df["occupation_code"], occupations_df["title"]))
    profiles: Dict[str, Dict[str, object]] = {}

    for occ_code, grp in occupation_skills_df.groupby("occupation_code"):
        title = occ_title.get(occ_code)
        if not title:
            continue
        sub = grp.copy()
        sub["weight"] = sub["importance_score"].fillna(
            sub["hot_technology"].apply(lambda h: 3.5 if h == 1 else 2.5)
        )
        sub = (
            sub.sort_values("weight", ascending=False)
            .drop_duplicates("skill_key")
            .head(max_skills_per_role)
        )
        skills_list = [
            {
                "skill_key": str(r.skill_key),
                "skill_name": str(r.canonical_name),
                "posting_mentions": 0,
                "share_pct": round(float(r.weight / 5.0 * 100), 2),
                "importance_score": float(r.importance_score) if pd.notna(r.importance_score) else None,
            }
            for r in sub.itertuples(index=False)
        ]
        profiles[str(title)] = {
            "role_name": str(title),
            "source_type": "onet_31_1",
            "occupation_code": str(occ_code),
            "posting_count": 0,
            "country_filter": None,
            "experience_distribution": {},
            "skills": skills_list,
        }
    return profiles


def _resolve_target_role(
    target_role: str,
    role_profiles: Dict[str, Dict[str, object]],
) -> Optional[str]:
    if not target_role or not role_profiles:
        return None
    if target_role in role_profiles:
        return target_role
    lower_map = {k.lower(): k for k in role_profiles}
    tl = target_role.strip().lower()
    if tl in lower_map:
        return lower_map[tl]
    # Substring fallback matching highest posting count
    matches = [k for k in role_profiles if tl in k.lower()]
    if not matches:
        return None
    return max(matches, key=lambda k: int(role_profiles[k].get("posting_count", 0)))


def analyze_skill_gap(
    profile: UserSkillProfile,
    target_role: str,
    role_profiles: Dict[str, Dict[str, object]],
    *,
    recognized_skill_keys: Optional[Set[str]] = None,
    top_skills: int = 20,
) -> Dict[str, object]:
    """Compare a user's normalized skills against a target role's real requirements."""
    resolved = _resolve_target_role(target_role, role_profiles)
    if resolved is None:
        return {
            "status": "role_not_found",
            "target_role": target_role,
            "resolved_role": None,
            "coverage_pct": 0.0,
            "weighted_coverage_pct": 0.0,
            "matched_skills": [],
            "missing_skills": [],
            "unrecognized_user_skills": [],
            "note": f"No dataset-backed skill profile found matching '{target_role}'.",
        }

    role_data = role_profiles[resolved]
    role_skills = list(role_data["skills"])[:top_skills]
    user_map = profile.normalized_skill_map()
    user_keys = set(user_map.keys())

    unrecognized: List[str] = []
    if recognized_skill_keys is not None:
        unrecognized = [
            disp for sk, disp in user_map.items() if sk not in recognized_skill_keys
        ]

    matched: List[Dict[str, object]] = []
    missing: List[Dict[str, object]] = []
    total_weight = 0.0
    matched_weight = 0.0

    for item in role_skills:
        sk = str(item["skill_key"])
        w = float(item.get("share_pct", 0.0)) or 1.0
        total_weight += w
        if sk in user_keys:
            matched.append(item)
            matched_weight += w
        else:
            missing.append(item)

    coverage_pct = round((len(matched) / len(role_skills)) * 100, 2) if role_skills else 0.0
    weighted_pct = round((matched_weight / total_weight) * 100, 2) if total_weight > 0 else 0.0

    # Important missing skills ordered by actual posting share / importance
    missing_sorted = sorted(missing, key=lambda x: float(x.get("share_pct", 0.0)), reverse=True)
    matched_sorted = sorted(matched, key=lambda x: float(x.get("share_pct", 0.0)), reverse=True)

    return {
        "status": "ok",
        "target_role": target_role,
        "resolved_role": resolved,
        "source_type": role_data.get("source_type"),
        "posting_count": int(role_data.get("posting_count", 0)),
        "total_role_skills_evaluated": len(role_skills),
        "user_skill_count": len(user_keys),
        "matched_count": len(matched_sorted),
        "missing_count": len(missing_sorted),
        "coverage_pct": coverage_pct,
        "weighted_coverage_pct": weighted_pct,
        "matched_skills": matched_sorted,
        "missing_skills": missing_sorted,
        "unrecognized_user_skills": unrecognized,
        "score_disclaimer": (
            "Skill coverage reflects overlap with observed posting requirements, "
            "not probability of receiving a job offer."
        ),
    }


def compare_skill_gaps_across_roles(
    profile: UserSkillProfile,
    target_roles: Sequence[str],
    role_profiles: Dict[str, Dict[str, object]],
    *,
    top_skills: int = 20,
) -> pd.DataFrame:
    """Compare skill coverage and gap counts across multiple target roles."""
    rows = []
    for role in target_roles:
        res = analyze_skill_gap(profile, role, role_profiles, top_skills=top_skills)
        if res["status"] != "ok":
            continue
        rows.append(
            {
                "role_name": res["resolved_role"],
                "posting_count": res["posting_count"],
                "skills_evaluated": res["total_role_skills_evaluated"],
                "matched_count": res["matched_count"],
                "missing_count": res["missing_count"],
                "coverage_pct": res["coverage_pct"],
                "weighted_coverage_pct": res["weighted_coverage_pct"],
                "top_missing_skills": ", ".join(
                    s["skill_name"] for s in res["missing_skills"][:4]
                ),
            }
        )
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values("weighted_coverage_pct", ascending=False)
        .reset_index(drop=True)
    )
