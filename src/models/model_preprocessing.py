"""Leakage-free feature preparation and artifact persistence for TalentFlow AI ML.

All scikit-learn transformers (`TfidfVectorizer`, `TruncatedSVD`,
`OneHotEncoder`, `StandardScaler`) are composed inside `Pipeline` /
`ColumnTransformer` objects so they are fitted **only on training data**.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from src.analytics.salary_analytics import filter_salary_cohort
from src.preprocessing.skill_normalizer import parse_skills_json

logger = logging.getLogger(__name__)

SAVED_MODELS_DIR: Path = config.BASE_DIR / "saved_models"


def safe_join_skills(raw_value: object) -> str:
    """Convert JSON-encoded skill list into a deterministic pipe-separated string."""
    skills = parse_skills_json(raw_value)
    return " | ".join(skills)


def prepare_salary_dataset(
    jobs_df: pd.DataFrame,
    salary_df: pd.DataFrame,
    *,
    currency: str = "USD",
    source_key: Optional[str] = "multi_ats_job_postings",
    min_records: int = 500,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, object]]:
    """Build clean single-currency `(X, y, groups, metadata)` for salary regression.

    Defaults to `multi_ats_job_postings` (NextGig-Rocks) because it provides
    consistent feature coverage across job title, country, experience level,
    employment type, work model, and required skills without cross-source
    schema-missingness confounding.
    """
    cohort, meta = filter_salary_cohort(salary_df, currency=currency, apply_outlier_bounds=True)
    if cohort.empty or jobs_df.empty:
        return pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=str), {
            **meta,
            "sufficient": False,
            "reason": "Empty salary cohort or jobs table.",
        }

    cols = [
        "job_id",
        "source_key",
        "normalized_title",
        "company_name",
        "country",
        "country_iso2",
        "experience_level",
        "employment_type",
        "work_model",
        "skills_required_raw",
    ]
    present_cols = [c for c in cols if c in jobs_df.columns]
    merged = cohort[["job_id", "annualized_mid", "currency", "frequency_std"]].merge(
        jobs_df[present_cols], on="job_id", how="inner"
    )
    if source_key is not None and "source_key" in merged.columns:
        merged = merged.loc[merged["source_key"] == source_key].copy()

    # Require non-empty job title and positive target
    merged = merged.loc[
        merged["normalized_title"].notna()
        & (merged["normalized_title"].astype(str).str.strip() != "")
        & merged["annualized_mid"].notna()
    ].copy()

    if len(merged) < min_records:
        return pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=str), {
            **meta,
            "source_key": source_key,
            "rows_available": int(len(merged)),
            "sufficient": False,
            "reason": f"Fewer than {min_records} valid records ({len(merged)}) available.",
        }

    X = pd.DataFrame(index=merged.index)
    X["title_text"] = merged["normalized_title"].fillna("").astype(str).str.strip()
    if "skills_required_raw" in merged.columns:
        X["skills_text"] = merged["skills_required_raw"].map(safe_join_skills)
        X["skill_count"] = X["skills_text"].map(
            lambda s: len([tok for tok in s.split(" | ") if tok]) if s else 0
        ).astype(float)
    else:
        X["skills_text"] = ""
        X["skill_count"] = 0.0

    # Use ISO-2 verified country label where present; preserve 'Unspecified' otherwise
    if "country_iso2" in merged.columns and "country" in merged.columns:
        X["country_cat"] = np.where(
            merged["country_iso2"].notna(),
            merged["country"].fillna("Unspecified").astype(str),
            "Unspecified",
        )
    else:
        X["country_cat"] = "Unspecified"

    for col, out_col in (
        ("experience_level", "experience_level"),
        ("employment_type", "employment_type"),
        ("work_model", "work_model"),
    ):
        if col in merged.columns:
            X[out_col] = merged[col].fillna("Unspecified").astype(str).str.strip()
            X.loc[X[out_col] == "", out_col] = "Unspecified"
        else:
            X[out_col] = "Unspecified"

    y = merged["annualized_mid"].astype(float).reset_index(drop=True)
    groups = (
        merged["company_name"].fillna("Unknown_Company").astype(str).reset_index(drop=True)
        if "company_name" in merged.columns
        else pd.Series([f"row_{i}" for i in range(len(merged))])
    )
    X = X.reset_index(drop=True)

    return X, y, groups, {
        **meta,
        "source_key": source_key,
        "rows_available": int(len(X)),
        "unique_companies": int(groups.nunique()),
        "sufficient": True,
        "features": list(X.columns),
    }


def build_salary_preprocessor(
    *,
    title_svd_components: int = 35,
    skill_svd_components: int = 25,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a leakage-free `ColumnTransformer` fitted only on `X_train`.

    Uses TF-IDF + TruncatedSVD on title & skill text, OneHotEncoder on
    categorical attributes, and median imputation + optional scaling on numeric.
    """
    title_pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=1500,
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
            ("svd", TruncatedSVD(n_components=title_svd_components, random_state=42)),
        ]
    )
    skills_pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    token_pattern=r"[^|]+",
                    max_features=600,
                    min_df=5,
                    sublinear_tf=True,
                ),
            ),
            ("svd", TruncatedSVD(n_components=skill_svd_components, random_state=42)),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unspecified")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=20,
                    sparse_output=False,
                ),
            ),
        ]
    )
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    return ColumnTransformer(
        transformers=[
            ("title", title_pipe, "title_text"),
            ("skills", skills_pipe, "skills_text"),
            ("cats", cat_pipe, ["country_cat", "experience_level", "employment_type", "work_model"]),
            ("nums", num_pipe, ["skill_count"]),
        ],
        remainder="drop",
    )


def prepare_clustering_corpus(
    jobs_df: pd.DataFrame,
    *,
    source_key: Optional[str] = "multi_ats_job_postings",
    require_skills: bool = True,
    max_rows: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Prepare deduplicated title + skill text corpus for job-role clustering."""
    if jobs_df.empty or "normalized_title" not in jobs_df.columns:
        return pd.DataFrame()
    df = jobs_df.copy()
    if source_key is not None and "source_key" in df.columns:
        df = df.loc[df["source_key"] == source_key].copy()
    df = df.loc[df["normalized_title"].notna()].copy()
    if require_skills and "skills_required_raw" in df.columns:
        df = df.loc[df["skills_required_raw"].notna()].copy()
    if df.empty:
        return df

    df["skills_list"] = (
        df["skills_required_raw"].map(parse_skills_json)
        if "skills_required_raw" in df.columns
        else [[] for _ in range(len(df))]
    )
    if require_skills:
        df = df.loc[df["skills_list"].map(len) > 0].copy()

    df["skills_text"] = df["skills_list"].map(lambda xs: " ".join(xs))
    # Weight title text slightly higher by repeating cleaned title once alongside skills
    df["combined_text"] = (
        df["normalized_title"].astype(str).str.strip()
        + " "
        + df["skills_text"].astype(str).str.strip()
    ).str.strip()

    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=random_state)

    keep_cols = [
        c
        for c in ("job_id", "normalized_title", "company_name", "country", "skills_list", "combined_text")
        if c in df.columns
    ]
    return df[keep_cols].reset_index(drop=True)


def save_artifact(obj: object, filename: str, output_dir: Path = SAVED_MODELS_DIR) -> Path:
    """Persist a fitted model pipeline or metadata bundle using joblib."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    joblib.dump(obj, path, compress=3)
    logger.info("Saved ML artifact: %s (%.2f MB)", path.name, path.stat().st_size / 1e6)
    return path


def load_artifact(filename: str, input_dir: Path = SAVED_MODELS_DIR) -> object:
    """Load a persisted joblib artifact."""
    path = input_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Saved model artifact not found: {path}")
    return joblib.load(path)
