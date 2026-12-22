"""Skill parsing, alias canonicalization, and taxonomy mapping utilities.

Parses JSON-encoded skill lists from job postings, normalizes spelling/casing
without inventing skills, and maps exact normalized matches to O*NET 31.1.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# Conservative canonicalization aliases (only unambiguous technical synonyms)
_SKILL_ALIASES: Dict[str, str] = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "sql": "SQL",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "aws": "Amazon Web Services",
    "amazon web services": "Amazon Web Services",
    "amazon web services (aws)": "Amazon Web Services",
    "gcp": "Google Cloud Platform",
    "google cloud": "Google Cloud Platform",
    "google cloud platform": "Google Cloud Platform",
    "azure": "Microsoft Azure",
    "microsoft azure": "Microsoft Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "nlp": "Natural Language Processing",
    "natural language processing": "Natural Language Processing",
    "excel": "Microsoft Excel",
    "ms excel": "Microsoft Excel",
    "microsoft excel": "Microsoft Excel",
    "power bi": "Microsoft Power BI",
    "powerbi": "Microsoft Power BI",
    "tableau": "Tableau",
    "git": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful api": "REST APIs",
    "restful apis": "REST APIs",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "node js": "Node.js",
    "c++": "C++",
    "c#": "C#",
    ".net": ".NET",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "hadoop": "Apache Hadoop",
    "apache hadoop": "Apache Hadoop",
    "etl": "ETL",
    "linux": "Linux",
    "java": "Java",
    "golang": "Go",
    "sap": "SAP",
    "salesforce": "Salesforce",
    "pos": "Point of Sale (POS)",
    "pos operation": "Point of Sale (POS)",
    "cpr": "CPR",
    "hipaa": "HIPAA",
}


def clean_skill_token(raw: str) -> Optional[str]:
    """Normalize whitespace and casing for a single raw skill string."""
    if not raw:
        return None
    text = re.sub(r"\s+", " ", str(raw)).strip(" \t\n\r,;|•·-")
    if len(text) < 2 or len(text) > 120:
        return None
    low = text.lower()
    if low in {"none", "null", "n/a", "na", "nan", "other", "misc", "etc"}:
        return None
    if low in _SKILL_ALIASES:
        return _SKILL_ALIASES[low]
    # Preserve acronyms & mixed-case technical names (e.g., JavaScript, SQL, DevOps)
    if text.islower():
        return text.title()
    return text


def skill_key(skill_name: str) -> str:
    """Create a deterministic lowercase lookup key for deduplication/matching."""
    return re.sub(r"\s+", " ", skill_name.strip().lower())


def parse_skills_json(raw_value: object) -> List[str]:
    """Safely parse a JSON-encoded list of skills from a job posting."""
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return []
    text = str(raw_value).strip()
    if not text or text in {"[]", "null", "None"}:
        return []
    parsed: List[object]
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            parsed = obj
        elif isinstance(obj, str):
            parsed = [obj]
        else:
            return []
    except (json.JSONDecodeError, TypeError):
        # Fallback only if clearly pipe- or comma-separated plain text
        if "|" in text:
            parsed = text.split("|")
        elif "," in text and not text.startswith("["):
            parsed = text.split(",")
        else:
            return []

    seen = set()
    cleaned: List[str] = []
    for item in parsed:
        if not isinstance(item, str):
            continue
        norm = clean_skill_token(item)
        if not norm:
            continue
        k = skill_key(norm)
        if k not in seen:
            seen.add(k)
            cleaned.append(norm)
    return cleaned


def build_onet_occupation_and_skill_tables(
    onet_tables: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build normalized `occupations`, taxonomy `skills`, and `occupation_skills`.

    Pivots O*NET `IM` (Importance) and `LV` (Level) scale rows cleanly into one
    row per `(occupation_code, skill_name, skill_category)`.
    """
    occ_raw = onet_tables.get("occupations", pd.DataFrame())
    zones_raw = onet_tables.get("job_zones", pd.DataFrame())

    if occ_raw.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    occupations = occ_raw.rename(
        columns={
            "O*NET-SOC Code": "occupation_code",
            "Title": "title",
            "Description": "description",
        }
    )[["occupation_code", "title", "description"]].copy()
    occupations["source_key"] = "onet_taxonomy"

    if not zones_raw.empty:
        zones = zones_raw[["O*NET-SOC Code", "Job Zone"]].rename(
            columns={"O*NET-SOC Code": "occupation_code", "Job Zone": "job_zone"}
        )
        occupations = occupations.merge(zones, on="occupation_code", how="left")
    else:
        occupations["job_zone"] = None

    # Combine rated O*NET skill/knowledge tables (pivot IM and LV scales)
    rel_parts: List[pd.DataFrame] = []
    for table_key, category in (
        ("essential_skills", "essential_skill"),
        ("transferable_skills", "transferable_skill"),
        ("knowledge", "knowledge"),
    ):
        df = onet_tables.get(table_key)
        if df is None or df.empty:
            continue
        piv = df.pivot_table(
            index=["O*NET-SOC Code", "Element ID", "Element Name"],
            columns="Scale ID",
            values="Data Value",
            aggfunc="first",
        ).reset_index()
        piv = piv.rename(
            columns={
                "O*NET-SOC Code": "occupation_code",
                "Element ID": "element_id",
                "Element Name": "skill_name_raw",
                "IM": "importance_score",
                "LV": "level_score",
            }
        )
        if "importance_score" not in piv.columns:
            piv["importance_score"] = None
        if "level_score" not in piv.columns:
            piv["level_score"] = None
        piv["skill_category"] = category
        piv["relation_type"] = "rated"
        piv["hot_technology"] = 0
        piv["in_demand"] = 0
        piv["source_key"] = "onet_taxonomy"
        rel_parts.append(
            piv[
                [
                    "occupation_code",
                    "element_id",
                    "skill_name_raw",
                    "skill_category",
                    "relation_type",
                    "importance_score",
                    "level_score",
                    "hot_technology",
                    "in_demand",
                    "source_key",
                ]
            ]
        )

    # Software & technology examples
    sw = onet_tables.get("software_skills")
    if sw is not None and not sw.empty:
        sw_clean = pd.DataFrame(
            {
                "occupation_code": sw["O*NET-SOC Code"].astype(str),
                "element_id": sw["Element ID"].astype(str),
                "skill_name_raw": sw["Workplace Example"].astype(str),
                "skill_category": "software_technology",
                "relation_type": "tool_example",
                "importance_score": None,
                "level_score": None,
                "hot_technology": (sw["Hot Technology"].astype(str).str.upper() == "Y").astype(int),
                "in_demand": (sw["In Demand"].astype(str).str.upper() == "Y").astype(int),
                "source_key": "onet_taxonomy",
            }
        )
        sw_clean = sw_clean.drop_duplicates(
            subset=["occupation_code", "skill_name_raw"]
        )
        rel_parts.append(sw_clean)

    occ_skills = pd.concat(rel_parts, ignore_index=True) if rel_parts else pd.DataFrame()
    if occ_skills.empty:
        return occupations, pd.DataFrame(), pd.DataFrame()

    occ_skills["canonical_name"] = occ_skills["skill_name_raw"].map(
        lambda v: clean_skill_token(str(v)) or str(v).strip()
    )
    occ_skills["skill_key"] = occ_skills["canonical_name"].map(skill_key)

    # Build taxonomy skills dimension
    tax_skills = (
        occ_skills.groupby("skill_key", as_index=False)
        .agg(
            skill_name=("canonical_name", "first"),
            skill_category=("skill_category", "first"),
            is_hot_technology=("hot_technology", "max"),
            is_in_demand=("in_demand", "max"),
            taxonomy_source=("source_key", "first"),
        )
    )
    tax_skills["in_onet"] = 1
    logger.info(
        "Built O*NET tables: %d occupations, %d unique taxonomy skills, %d occupation-skill links",
        len(occupations),
        len(tax_skills),
        len(occ_skills),
    )
    return occupations, tax_skills, occ_skills


def build_unified_skills_and_job_links(
    jobs_df: pd.DataFrame,
    onet_skills_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract job-posting skills, unify with O*NET taxonomy, and build `job_skills`."""
    # Seed registry from O*NET taxonomy skills
    registry: Dict[str, Dict[str, object]] = {}
    if not onet_skills_df.empty:
        for row in onet_skills_df.itertuples(index=False):
            registry[row.skill_key] = {
                "skill_key": row.skill_key,
                "skill_name": row.skill_name,
                "skill_category": row.skill_category,
                "taxonomy_source": "onet_taxonomy",
                "in_onet": 1,
                "is_hot_technology": int(row.is_hot_technology),
                "is_in_demand": int(row.is_in_demand),
                "mention_count": 0,
            }

    links: List[Tuple[str, str, str]] = []
    if "skills_required_raw" in jobs_df.columns:
        subset = jobs_df.loc[
            jobs_df["skills_required_raw"].notna(),
            ["job_id", "source_key", "skills_required_raw"],
        ]
        for row in subset.itertuples(index=False):
            parsed = parse_skills_json(row.skills_required_raw)
            for sname in parsed:
                sk = skill_key(sname)
                if sk in registry:
                    registry[sk]["mention_count"] = int(registry[sk]["mention_count"]) + 1
                else:
                    registry[sk] = {
                        "skill_key": sk,
                        "skill_name": sname,
                        "skill_category": "job_extracted",
                        "taxonomy_source": "job_postings_only",
                        "in_onet": 0,
                        "is_hot_technology": 0,
                        "is_in_demand": 0,
                        "mention_count": 1,
                    }
                links.append((row.job_id, sk, row.source_key))

    skills_df = pd.DataFrame(registry.values()).sort_values(
        by=["mention_count", "in_onet", "skill_name"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    skills_df.insert(0, "skill_id", range(1, len(skills_df) + 1))

    key_to_id = dict(zip(skills_df["skill_key"], skills_df["skill_id"]))
    job_skills_df = pd.DataFrame(
        [(jid, key_to_id[sk], src) for jid, sk, src in links],
        columns=["job_id", "skill_id", "source_key"],
    ).drop_duplicates(subset=["job_id", "skill_id"])

    matched_count = int(((skills_df["in_onet"] == 1) & (skills_df["mention_count"] > 0)).sum())
    logger.info(
        "Built unified skills: %d total (%d observed in jobs, %d exact-matched to O*NET), %d job_skills links",
        len(skills_df),
        int((skills_df["mention_count"] > 0).sum()),
        matched_count,
        len(job_skills_df),
    )
    return skills_df, job_skills_df
