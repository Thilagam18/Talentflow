"""Personalized learning priority ranking and roadmap generator.

Ranks missing skills strictly from observed dataset frequencies, cross-role
transferability, and O*NET 31.1 Hot Technology / taxonomy indicators. Never
fabricates external courses, certifications, or resource URLs.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

import pandas as pd


def build_learning_roadmap(
    gap_result: Dict[str, object],
    role_profiles: Dict[str, Dict[str, object]],
    skills_df: pd.DataFrame,
    *,
    max_skills: int = 15,
) -> pd.DataFrame:
    """Rank missing skills and assign priority tiers & suggested sequence.

    Scoring weights (0–100):
    - 45% target-role posting frequency (`share_pct`)
    - 25% cross-role transferability (count of roles requiring the skill)
    - 15% global market mention frequency
    - 15% O*NET 31.1 taxonomy / Hot Technology reinforcement
    """
    missing = gap_result.get("missing_skills", []) if gap_result else []
    if not missing:
        return pd.DataFrame(
            columns=[
                "sequence_order",
                "skill_name",
                "priority_tier",
                "priority_score",
                "target_role_share_pct",
                "roles_requiring_skill",
                "global_mentions",
                "in_onet",
                "is_hot_technology",
                "rationale",
            ]
        )

    # Cross-role demand count across all available role profiles
    cross_role_counter: Counter[str] = Counter()
    for rdata in role_profiles.values():
        keys_in_role = {str(s["skill_key"]) for s in rdata.get("skills", [])}
        cross_role_counter.update(keys_in_role)
    max_cross_roles = max(cross_role_counter.values(), default=1)

    # Global skill metadata lookup (case-folded)
    global_mentions_map: Dict[str, int] = {}
    in_onet_map: Dict[str, int] = {}
    hot_tech_map: Dict[str, int] = {}
    if not skills_df.empty and "skill_key" in skills_df.columns:
        grp = skills_df.groupby("skill_key", as_index=False).agg(
            mention_count=("mention_count", "sum") if "mention_count" in skills_df.columns else ("skill_key", "count"),
            in_onet=("in_onet", "max") if "in_onet" in skills_df.columns else ("skill_key", "count"),
            is_hot_technology=("is_hot_technology", "max") if "is_hot_technology" in skills_df.columns else ("skill_key", "count"),
        )
        global_mentions_map = dict(zip(grp["skill_key"], grp["mention_count"].astype(int)))
        in_onet_map = dict(zip(grp["skill_key"], grp["in_onet"].astype(int))) if "in_onet" in skills_df.columns else {}
        hot_tech_map = dict(zip(grp["skill_key"], grp["is_hot_technology"].astype(int))) if "is_hot_technology" in skills_df.columns else {}

    max_global = max(
        (global_mentions_map.get(str(s["skill_key"]), 0) for s in missing),
        default=1,
    )
    if max_global <= 0:
        max_global = 1
    max_role_share = max((float(s.get("share_pct", 0.0)) for s in missing), default=1.0)
    if max_role_share <= 0:
        max_role_share = 1.0

    rows: List[Dict[str, object]] = []
    for item in missing:
        sk = str(item["skill_key"])
        sname = str(item["skill_name"])
        role_share = float(item.get("share_pct", 0.0))
        cross_roles = int(cross_role_counter.get(sk, 0))
        g_mentions = int(global_mentions_map.get(sk, 0))
        in_onet = int(in_onet_map.get(sk, 0))
        is_hot = int(hot_tech_map.get(sk, 0))

        role_norm = role_share / max_role_share
        cross_norm = cross_roles / max_cross_roles if max_cross_roles > 0 else 0.0
        global_norm = g_mentions / max_global
        tax_bonus = 1.0 if is_hot else (0.6 if in_onet else 0.0)

        priority_score = round(
            (0.45 * role_norm + 0.25 * cross_norm + 0.15 * global_norm + 0.15 * tax_bonus) * 100.0,
            1,
        )

        if priority_score >= 60.0:
            tier = "High Priority"
        elif priority_score >= 35.0:
            tier = "Medium Priority"
        else:
            tier = "Additional Recommended"

        reasons = [f"{role_share:.1f}% of target-role postings"]
        if cross_roles >= 5:
            reasons.append(f"appears across {cross_roles} roles")
        if is_hot:
            reasons.append("O*NET Hot Technology")
        elif in_onet:
            reasons.append("recognized in O*NET 31.1")

        rows.append(
            {
                "skill_name": sname,
                "priority_tier": tier,
                "priority_score": priority_score,
                "target_role_share_pct": round(role_share, 2),
                "roles_requiring_skill": cross_roles,
                "global_mentions": g_mentions,
                "in_onet": in_onet,
                "is_hot_technology": is_hot,
                "rationale": "; ".join(reasons),
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values(["priority_score", "target_role_share_pct", "global_mentions"], ascending=False)
        .head(max_skills)
        .reset_index(drop=True)
    )
    df.insert(0, "sequence_order", range(1, len(df) + 1))
    return df


def summarize_roadmap_tiers(roadmap_df: pd.DataFrame) -> Dict[str, List[str]]:
    """Group prioritized roadmap skills into readable High / Medium / Additional buckets."""
    tiers = {
        "High Priority": [],
        "Medium Priority": [],
        "Additional Recommended": [],
    }
    if roadmap_df.empty:
        return tiers
    for row in roadmap_df.itertuples(index=False):
        tier = str(row.priority_tier)
        if tier in tiers:
            tiers[tier].append(str(row.skill_name))
    return tiers
