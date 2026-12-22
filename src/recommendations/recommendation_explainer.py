"""Explainable narratives and reusable SaaS Plotly charts for recommendations.

Every explanation cites exact observed counts, percentages, and matched/missing
skills without inventing outcomes, course links, or hiring probabilities.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go

import config
from src.analytics.chart_builder import _apply_saas_layout, _empty_figure


def explain_career_recommendation(row: Dict[str, object]) -> str:
    """Generate a transparent plain-English rationale for one recommended role."""
    role = str(row.get("role_name", "Unknown role"))
    score = row.get("compatibility_score", 0.0)
    overlap = row.get("weighted_overlap_pct", 0.0)
    sim = row.get("skill_similarity_pct", 0.0)
    postings = int(row.get("posting_count", 0))
    matched = row.get("matched_skills", []) or []
    missing = row.get("missing_skills", []) or []
    exp_fit = row.get("experience_fit_pct")

    parts = [
        f"**{role}** scores **{score}/100** compatibility (not a hiring probability) "
        f"across **{postings:,}** skill-annotated job postings.",
        f"Weighted skill overlap is **{overlap}%** and TF-IDF skill similarity is **{sim}%**.",
    ]
    if matched:
        parts.append(f"Matching skills ({len(matched)}): {', '.join(matched[:6])}.")
    if missing:
        parts.append(f"Key skills to close ({len(missing)}): {', '.join(missing[:5])}.")
    if exp_fit is not None:
        parts.append(f"Experience-level alignment in observed postings: **{exp_fit}%**.")
    else:
        parts.append("Experience-level data was not specified for this comparison.")
    return " ".join(parts)


def explain_all_recommendations(recs_df: pd.DataFrame) -> List[str]:
    """Return ordered explanations corresponding to each row of `recs_df`."""
    if recs_df.empty:
        return []
    return [explain_career_recommendation(row) for row in recs_df.to_dict(orient="records")]


# ---------------------------------------------------------------------------
# Plotly Visualizations for Skill Gaps, Recommendations & Learning Roadmap
# ---------------------------------------------------------------------------
def plot_skill_coverage_gauge(
    coverage_pct: float,
    role_name: str,
    *,
    subtitle: str = "Demand-weighted skill overlap (NOT hiring probability)",
    height: int = 320,
) -> go.Figure:
    """Create a clean SaaS gauge displaying skill coverage percentage."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(float(coverage_pct), 1),
            number={"suffix": "%", "font": {"color": config.COLOR_PALETTE["primary"], "size": 36}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#CBD5E1"},
                "bar": {"color": config.COLOR_PALETTE["accent"]},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "#FEE2E2"},
                    {"range": [40, 70], "color": "#FEF3C7"},
                    {"range": [70, 100], "color": "#CCFBF1"},
                ],
            },
        )
    )
    return _apply_saas_layout(
        fig,
        title=f"Skill Coverage — {role_name}",
        subtitle=subtitle,
        height=height,
    )


def plot_matched_vs_missing_skills(
    gap_result: Dict[str, object],
    *,
    height: int = 440,
) -> go.Figure:
    """Stacked/colored horizontal comparison of matched vs. missing role skills."""
    if not gap_result or gap_result.get("status") != "ok":
        return _empty_figure("Matched vs. Missing Skills", "No target role selected.")
    matched = gap_result.get("matched_skills", []) or []
    missing = gap_result.get("missing_skills", []) or []
    rows = []
    for m in matched:
        rows.append({"skill_name": m["skill_name"], "share_pct": m["share_pct"], "status": "Matched"})
    for m in missing:
        rows.append({"skill_name": m["skill_name"], "share_pct": m["share_pct"], "status": "Missing"})
    if not rows:
        return _empty_figure("Matched vs. Missing Skills")

    df = pd.DataFrame(rows).sort_values("share_pct", ascending=True).tail(20)
    color_map = {"Matched": config.COLOR_PALETTE["secondary"], "Missing": config.COLOR_PALETTE["warning"]}
    fig = go.Figure()
    for status in ("Matched", "Missing"):
        sub = df.loc[df["status"] == status]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                x=sub["share_pct"],
                y=sub["skill_name"],
                orientation="h",
                name=status,
                marker=dict(color=color_map[status]),
                hovertemplate="<b>%{y}</b><br>Target Role Share: %{x:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="% of Target-Role Postings Requiring Skill")
    fig.update_yaxes(title_text="")
    return _apply_saas_layout(
        fig,
        title=f"Skill Breakdown — {gap_result.get('resolved_role')}",
        subtitle=f"{gap_result.get('matched_count', 0)} matched · {gap_result.get('missing_count', 0)} missing",
        height=height,
    )


def plot_career_compatibility(
    recs_df: pd.DataFrame,
    *,
    height: int = 400,
) -> go.Figure:
    """Horizontal bar comparison of top recommended career compatibility scores."""
    if recs_df.empty or not {"role_name", "compatibility_score"}.issubset(recs_df.columns):
        return _empty_figure("Career Recommendations", "Enter skills to view recommendations.")
    plot_df = recs_df.sort_values("compatibility_score", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=plot_df["compatibility_score"],
            y=plot_df["role_name"],
            orientation="h",
            marker=dict(color=config.COLOR_PALETTE["accent"]),
            customdata=plot_df[["matched_count", "missing_count", "posting_count"]],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Compatibility: %{x:.1f}/100<br>"
                "Matched: %{customdata[0]} · Missing: %{customdata[1]}<br>"
                "Postings: %{customdata[2]:,}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title_text="Compatibility Score (0–100, NOT hiring probability)", range=[0, 100])
    fig.update_yaxes(title_text="")
    return _apply_saas_layout(
        fig,
        title="Top Recommended Career Paths",
        subtitle="Content-based skill similarity, overlap, market demand & experience fit",
        height=height,
    )


def plot_role_gap_comparison(
    comparison_df: pd.DataFrame,
    *,
    height: int = 380,
) -> go.Figure:
    """Grouped bar chart comparing skill coverage across multiple target roles."""
    if comparison_df.empty:
        return _empty_figure("Multi-Role Skill Gap Comparison")
    fig = go.Figure(
        [
            go.Bar(
                name="Matched Skills",
                x=comparison_df["role_name"],
                y=comparison_df["matched_count"],
                marker=dict(color=config.COLOR_PALETTE["secondary"]),
            ),
            go.Bar(
                name="Missing Skills",
                x=comparison_df["role_name"],
                y=comparison_df["missing_count"],
                marker=dict(color=config.COLOR_PALETTE["warning"]),
            ),
        ]
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Skill Count")
    return _apply_saas_layout(
        fig,
        title="Matched vs. Missing Skills Across Target Roles",
        height=height,
    )


def plot_learning_roadmap(
    roadmap_df: pd.DataFrame,
    *,
    height: int = 440,
) -> go.Figure:
    """Horizontal priority chart for the personalized skill learning sequence."""
    if roadmap_df.empty:
        return _empty_figure("Prioritized Learning Roadmap", "No missing skills identified.")
    plot_df = roadmap_df.sort_values("priority_score", ascending=True)
    tier_colors = {
        "High Priority": config.COLOR_PALETTE["danger"],
        "Medium Priority": config.COLOR_PALETTE["warning"],
        "Additional Recommended": config.COLOR_PALETTE["accent"],
    }
    colors = [tier_colors.get(t, config.COLOR_PALETTE["accent"]) for t in plot_df["priority_tier"]]
    fig = go.Figure(
        go.Bar(
            x=plot_df["priority_score"],
            y=plot_df["skill_name"],
            orientation="h",
            marker=dict(color=colors),
            customdata=plot_df[["priority_tier", "target_role_share_pct", "roles_requiring_skill"]],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Priority Score: %{x:.1f}/100 (%{customdata[0]})<br>"
                "Target Role Share: %{customdata[1]:.1f}%<br>"
                "Roles Requiring Skill: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title_text="Priority Score (0–100)", range=[0, 100])
    fig.update_yaxes(title_text="")
    return _apply_saas_layout(
        fig,
        title="Personalized Learning Priority Roadmap",
        subtitle="Ranked by role frequency, cross-role transferability, global demand & O*NET flags",
        height=height,
    )
