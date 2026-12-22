"""Skill demand, taxonomy classification, co-occurrence, and role/country analytics.

Uses skill-annotated posting counts (e.g., NextGig-Rocks rows with non-null
`skills_required_raw`) as the denominator for posting-share percentages so
skill demand is never artificially diluted by sources lacking skill text.
"""

from __future__ import annotations

from typing import Dict, Optional, Set

import pandas as pd

# Documented keyword rules supplementing O*NET 31.1 taxonomy categories.
_TECHNICAL_TERMS: Set[str] = {
    "python", "sql", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "r", "php", "ruby", "scala", "kotlin", "swift", "html", "css", "react", "angular",
    "vue", "node.js", "django", "flask", "fastapi", "spring boot", ".net",
    "amazon web services", "microsoft azure", "google cloud platform", "docker",
    "kubernetes", "terraform", "ansible", "linux", "unix", "git", "ci/cd", "devops",
    "machine learning", "deep learning", "artificial intelligence", "data analysis",
    "data science", "data engineering", "data visualization", "data modeling",
    "natural language processing", "computer vision", "tensorflow", "pytorch",
    "scikit-learn", "pandas", "numpy", "apache spark", "apache hadoop", "airflow",
    "dbt", "snowflake", "databricks", "bigquery", "redshift", "etl", "elt",
    "postgresql", "mysql", "mongodb", "redis", "oracle", "sql server", "nosql",
    "microsoft excel", "microsoft power bi", "tableau", "looker", "sap", "salesforce",
    "cybersecurity", "network security", "penetration testing", "cloud computing",
    "rest apis", "graphql", "microservices", "software development", "agile",
    "scrum", "jira", "qa testing", "test automation", "selenium", "plc programming",
    "cad", "autocad", "solidworks", "gis", "pos", "point of sale (pos)", "ehr",
    "data entry", "microsoft office", "google workspace",
}

_NON_TECHNICAL_TERMS: Set[str] = {
    "communication", "verbal communication", "written communication",
    "customer service", "teamwork", "team collaboration", "collaboration",
    "leadership", "team leadership", "problem solving", "critical thinking",
    "time management", "adaptability", "flexibility", "organization",
    "organizational skills", "interpersonal skills", "active listening",
    "conflict resolution", "negotiation", "decision making", "attention to detail",
    "multitasking", "creativity", "emotional intelligence", "empathy",
    "mentoring", "coaching", "stakeholder management", "client relations",
    "relationship building", "presentation skills", "public speaking",
    "work ethic", "self-motivation", "reliability", "patience", "stress management",
    "cultural competence", "active learning", "social perceptiveness",
    "critical thinking", "persuasion", "coordination", "service orientation",
}


def classify_skill_type(skill_name: object, skill_category: object = None) -> str:
    """Classify a skill conservatively as technical, non_technical, or domain_or_other."""
    cat = str(skill_category or "").strip().lower()
    if cat == "software_technology":
        return "technical"
    if cat == "transferable_skill":
        return "non_technical"

    name = str(skill_name or "").strip().lower()
    if name in _TECHNICAL_TERMS:
        return "technical"
    if name in _NON_TECHNICAL_TERMS:
        return "non_technical"
    if any(
        tok in name
        for tok in (
            "programming", "software", "database", "cloud", "analytics",
            "engineering", "cybersecurity", "networking", "machine learning",
            "automation", "coding", "scripting", "sql",
        )
    ):
        return "technical"
    if any(
        tok in name
        for tok in (
            "communication", "leadership", "teamwork", "collaboration",
            "customer service", "interpersonal", "negotiation", "mentoring",
            "problem solving", "time management",
        )
    ):
        return "non_technical"
    return "domain_or_other"


def _skill_annotated_job_count(jobs_df: pd.DataFrame, job_skills_df: pd.DataFrame) -> int:
    if not jobs_df.empty and "skills_required_raw" in jobs_df.columns:
        cnt = int(jobs_df["skills_required_raw"].notna().sum())
        if cnt > 0:
            return cnt
    if not job_skills_df.empty and "job_id" in job_skills_df.columns:
        return int(job_skills_df["job_id"].nunique())
    return 0


def top_demanded_skills(
    skills_df: pd.DataFrame,
    job_skills_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    top_n: int = 20,
    skill_type: Optional[str] = None,
) -> pd.DataFrame:
    """Rank most demanded skills using skill-annotated postings as denominator."""
    if skills_df.empty or "skill_name" not in skills_df.columns:
        return pd.DataFrame(
            columns=[
                "skill_name",
                "skill_category",
                "skill_type",
                "in_onet",
                "is_hot_technology",
                "mention_count",
                "share_of_annotated_jobs_pct",
            ]
        )

    denom = _skill_annotated_job_count(jobs_df, job_skills_df)
    df = skills_df.copy()
    if "mention_count" not in df.columns:
        if job_skills_df.empty or "skill_id" not in job_skills_df.columns:
            return pd.DataFrame()
        counts = job_skills_df.groupby("skill_id").size().rename("mention_count")
        df = df.merge(counts, on="skill_id", how="left")
        df["mention_count"] = df["mention_count"].fillna(0).astype(int)

    df = df.loc[df["mention_count"] > 0].copy()
    df["skill_type"] = [
        classify_skill_type(n, c)
        for n, c in zip(df["skill_name"], df.get("skill_category", [None] * len(df)))
    ]
    if skill_type is not None:
        df = df.loc[df["skill_type"] == skill_type]

    df = df.sort_values("mention_count", ascending=False).head(top_n).copy()
    df["share_of_annotated_jobs_pct"] = (
        ((df["mention_count"] / denom) * 100).round(2) if denom > 0 else 0.0
    )
    cols = [
        c
        for c in (
            "skill_name",
            "skill_category",
            "skill_type",
            "in_onet",
            "is_hot_technology",
            "mention_count",
            "share_of_annotated_jobs_pct",
        )
        if c in df.columns
    ]
    return df[cols].reset_index(drop=True)


def skills_by_job_role(
    jobs_df: pd.DataFrame,
    job_skills_df: pd.DataFrame,
    skills_df: pd.DataFrame,
    top_roles: int = 10,
    top_skills: int = 15,
) -> pd.DataFrame:
    """Build a role × skill mention matrix across the top skill-annotated roles."""
    if jobs_df.empty or job_skills_df.empty or skills_df.empty:
        return pd.DataFrame()
    if "normalized_title" not in jobs_df.columns or "job_id" not in jobs_df.columns:
        return pd.DataFrame()

    merged = (
        job_skills_df[["job_id", "skill_id"]]
        .merge(jobs_df[["job_id", "normalized_title"]].dropna(), on="job_id", how="inner")
        .merge(skills_df[["skill_id", "skill_name"]], on="skill_id", how="inner")
    )
    if merged.empty:
        return pd.DataFrame()

    roles_sel = merged["normalized_title"].value_counts().head(top_roles).index
    sub = merged.loc[merged["normalized_title"].isin(roles_sel)]
    skills_sel = sub["skill_name"].value_counts().head(top_skills).index
    sub = sub.loc[sub["skill_name"].isin(skills_sel)]

    matrix = pd.crosstab(sub["normalized_title"], sub["skill_name"])
    # Order rows/cols by total frequency for clean heatmap readability
    matrix = matrix.loc[
        matrix.sum(axis=1).sort_values(ascending=False).index,
        matrix.sum(axis=0).sort_values(ascending=False).index,
    ]
    return matrix


def skills_by_country(
    jobs_df: pd.DataFrame,
    job_skills_df: pd.DataFrame,
    skills_df: pd.DataFrame,
    country: Optional[str] = None,
    top_countries: int = 10,
    top_skills: int = 15,
) -> pd.DataFrame:
    """Analyze skill demand for a specific country or as a country × skill matrix."""
    if jobs_df.empty or job_skills_df.empty or skills_df.empty:
        return pd.DataFrame()
    if "country" not in jobs_df.columns or "job_id" not in jobs_df.columns:
        return pd.DataFrame()

    jobs_sub = jobs_df[["job_id", "country", "country_iso2"]].dropna(subset=["country"])
    if "country_iso2" in jobs_sub.columns:
        jobs_sub = jobs_sub.loc[jobs_sub["country_iso2"].notna()]
    if country is not None:
        jobs_sub = jobs_sub.loc[jobs_sub["country"] == country]

    merged = (
        job_skills_df[["job_id", "skill_id"]]
        .merge(jobs_sub[["job_id", "country"]], on="job_id", how="inner")
        .merge(skills_df[["skill_id", "skill_name"]], on="skill_id", how="inner")
    )
    if merged.empty:
        return pd.DataFrame()

    if country is not None:
        denom = int(jobs_sub["job_id"].nunique())
        out = merged["skill_name"].value_counts().head(top_skills).reset_index()
        out.columns = ["skill_name", "mention_count"]
        out["country"] = country
        out["share_pct"] = ((out["mention_count"] / denom) * 100).round(2) if denom > 0 else 0.0
        return out[["country", "skill_name", "mention_count", "share_pct"]]

    countries_sel = merged["country"].value_counts().head(top_countries).index
    sub = merged.loc[merged["country"].isin(countries_sel)]
    skills_sel = sub["skill_name"].value_counts().head(top_skills).index
    sub = sub.loc[sub["skill_name"].isin(skills_sel)]
    matrix = pd.crosstab(sub["country"], sub["skill_name"])
    return matrix.loc[
        matrix.sum(axis=1).sort_values(ascending=False).index,
        matrix.sum(axis=0).sort_values(ascending=False).index,
    ]


def skill_cooccurrence(
    job_skills_df: pd.DataFrame,
    skills_df: pd.DataFrame,
    top_skills_pool: int = 30,
    top_pairs: int = 25,
) -> pd.DataFrame:
    """Identify skill pairs that most frequently co-occur inside the same posting.

    Uses sparse matrix multiplication (`M.T @ M`) for fast exact pair counts on
    tens of thousands of job postings.
    """
    if job_skills_df.empty or skills_df.empty:
        return pd.DataFrame(columns=["skill_a", "skill_b", "cooccurrence_count"])

    import numpy as np
    from scipy.sparse import csr_matrix

    top_ids = (
        job_skills_df["skill_id"].value_counts().head(top_skills_pool).index.tolist()
    )
    if len(top_ids) < 2:
        return pd.DataFrame(columns=["skill_a", "skill_b", "cooccurrence_count"])

    sub = (
        job_skills_df.loc[job_skills_df["skill_id"].isin(top_ids), ["job_id", "skill_id"]]
        .drop_duplicates()
    )
    if sub.empty:
        return pd.DataFrame(columns=["skill_a", "skill_b", "cooccurrence_count"])

    job_codes = pd.Categorical(sub["job_id"]).codes
    skill_map = {sid: idx for idx, sid in enumerate(top_ids)}
    skill_codes = sub["skill_id"].map(skill_map).to_numpy()
    data = np.ones(len(sub), dtype=np.int32)

    n_jobs = int(job_codes.max()) + 1
    n_skills = len(top_ids)
    mat = csr_matrix((data, (job_codes, skill_codes)), shape=(n_jobs, n_skills))
    cooc = (mat.T @ mat).toarray()

    id_to_name = dict(zip(skills_df["skill_id"], skills_df["skill_name"]))
    rows = []
    for i in range(n_skills):
        for j in range(i + 1, n_skills):
            cnt = int(cooc[i, j])
            if cnt > 0:
                rows.append((id_to_name.get(top_ids[i], str(top_ids[i])), id_to_name.get(top_ids[j], str(top_ids[j])), cnt))

    if not rows:
        return pd.DataFrame(columns=["skill_a", "skill_b", "cooccurrence_count"])

    rows.sort(key=lambda x: x[2], reverse=True)
    return pd.DataFrame(rows[:top_pairs], columns=["skill_a", "skill_b", "cooccurrence_count"])


def occupation_skill_distribution(
    occupations_df: pd.DataFrame,
    occupation_skills_df: pd.DataFrame,
    top_n: int = 20,
) -> Dict[str, pd.DataFrame]:
    """Summarize O*NET 31.1 skill breadth per occupation and top software tools."""
    empty = pd.DataFrame()
    if occupations_df.empty or occupation_skills_df.empty:
        return {"by_category": empty, "top_occupations": empty, "top_hot_tools": empty}

    by_cat = (
        occupation_skills_df.groupby("skill_category", as_index=False)
        .agg(
            link_count=("canonical_name", "count"),
            unique_skills=("skill_key", "nunique"),
            occupations_covered=("occupation_code", "nunique"),
        )
        .sort_values("link_count", ascending=False)
    )

    occ_counts = (
        occupation_skills_df.groupby("occupation_code", as_index=False)
        .agg(total_skills=("skill_key", "nunique"))
        .merge(occupations_df[["occupation_code", "title"]], on="occupation_code", how="left")
        .sort_values("total_skills", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    hot_tools = (
        occupation_skills_df.loc[
            (occupation_skills_df["skill_category"] == "software_technology")
            & (occupation_skills_df["hot_technology"] == 1)
        ]
        .groupby("canonical_name", as_index=False)
        .agg(occupation_count=("occupation_code", "nunique"))
        .sort_values("occupation_count", ascending=False)
        .head(top_n)
        .rename(columns={"canonical_name": "skill_name"})
        .reset_index(drop=True)
    )
    return {
        "by_category": by_cat,
        "top_occupations": occ_counts,
        "top_hot_tools": hot_tools,
    }


def check_emerging_skills_feasibility(
    jobs_df: pd.DataFrame,
    job_skills_df: pd.DataFrame,
    min_months_per_skill: int = 6,
) -> Dict[str, object]:
    """Assess whether emerging-skill growth rates can be computed reliably."""
    if jobs_df.empty or job_skills_df.empty or "year_month" not in jobs_df.columns:
        return {
            "feasible": False,
            "months_with_skills": 0,
            "dominant_month": None,
            "dominant_month_share_pct": 0.0,
            "reason": "Missing dated skill-annotated postings.",
        }
    skill_job_ids = set(job_skills_df["job_id"].unique())
    dated = jobs_df.loc[
        jobs_df["job_id"].isin(skill_job_ids) & jobs_df["year_month"].notna(),
        "year_month",
    ]
    if dated.empty:
        return {
            "feasible": False,
            "months_with_skills": 0,
            "dominant_month": None,
            "dominant_month_share_pct": 0.0,
            "reason": "No dated postings contain extracted skills.",
        }
    counts = dated.value_counts()
    top_month = str(counts.index[0])
    top_share = round(float(counts.iloc[0] / counts.sum() * 100), 2)
    feasible = (len(counts) >= min_months_per_skill) and (top_share < 50.0)
    reason = (
        "Sufficient multi-month skill observations exist."
        if feasible
        else (
            f"Skill-annotated postings are concentrated in a single snapshot month "
            f"({top_month}: {top_share:.2f}% of dated skill postings; "
            f"{dated.shape[0]:,} dated out of {len(skill_job_ids):,} skill postings). "
            "Emerging-skill growth rates cannot be estimated reliably without "
            "longitudinal monthly snapshots."
        )
    )
    return {
        "feasible": feasible,
        "months_with_skills": int(len(counts)),
        "dominant_month": top_month,
        "dominant_month_share_pct": top_share,
        "reason": reason,
    }
