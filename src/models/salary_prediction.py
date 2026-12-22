"""Leakage-free single-currency salary prediction models for TalentFlow AI.

Evaluates:
- Naive Median Baseline (`DummyRegressor`)
- Linear Regression (`Ridge`-free standard `LinearRegression` on compact SVD+OHE)
- Random Forest Regressor
- Gradient Boosting Regressor

Uses `GroupShuffleSplit` grouped by `company_name` so duplicate employer salary
templates cannot leak between training and held-out test sets.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src.models.model_evaluation import compare_models_table, compute_regression_metrics
from src.models.model_preprocessing import (
    build_salary_preprocessor,
    prepare_salary_dataset,
    save_artifact,
)

logger = logging.getLogger(__name__)


def train_and_evaluate_salary_models(
    jobs_df: pd.DataFrame,
    salary_df: pd.DataFrame,
    *,
    currency: str = "USD",
    source_key: Optional[str] = "multi_ats_job_postings",
    test_size: float = 0.2,
    random_state: int = 42,
    save_best: bool = True,
    artifact_name: str = "salary_predictor_usd.joblib",
) -> Dict[str, object]:
    """Train, compare, and persist single-currency salary regression models."""
    X, y, groups, meta = prepare_salary_dataset(
        jobs_df,
        salary_df,
        currency=currency,
        source_key=source_key,
    )
    if not meta.get("sufficient", False):
        return {
            "status": "insufficient_data",
            "metadata": meta,
            "model_comparison": pd.DataFrame(),
            "best_model_name": None,
            "best_pipeline": None,
            "test_predictions": pd.DataFrame(),
            "saved_path": None,
        }

    # Employer-grouped split prevents identical multi-location batch leaks
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()

    logger.info(
        "Salary ML split (%s / %s): train=%d (%d companies), test=%d (%d companies)",
        currency,
        source_key,
        len(X_train),
        groups.iloc[train_idx].nunique(),
        len(X_test),
        groups.iloc[test_idx].nunique(),
    )

    # Fit each preprocessor STRICTLY inside its Pipeline on X_train only.
    candidates: Dict[str, Pipeline] = {
        "Median Baseline": Pipeline(
            [("reg", DummyRegressor(strategy="median"))]
        ),
        "Linear Regression": Pipeline(
            [
                ("prep", build_salary_preprocessor(scale_numeric=True)),
                (
                    "reg",
                    TransformedTargetRegressor(
                        regressor=LinearRegression(),
                        func=np.log1p,
                        inverse_func=np.expm1,
                    ),
                ),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            [
                ("prep", build_salary_preprocessor(scale_numeric=False)),
                (
                    "reg",
                    TransformedTargetRegressor(
                        regressor=RandomForestRegressor(
                            n_estimators=120,
                            max_depth=16,
                            min_samples_leaf=4,
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                        func=np.log1p,
                        inverse_func=np.expm1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting Regressor": Pipeline(
            [
                ("prep", build_salary_preprocessor(scale_numeric=False)),
                (
                    "reg",
                    TransformedTargetRegressor(
                        regressor=GradientBoostingRegressor(
                            n_estimators=180,
                            max_depth=5,
                            learning_rate=0.08,
                            subsample=0.85,
                            random_state=random_state,
                        ),
                        func=np.log1p,
                        inverse_func=np.expm1,
                    ),
                ),
            ]
        ),
    }

    eval_rows: List[Dict[str, object]] = []
    predictions: Dict[str, np.ndarray] = {}
    fitted: Dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        logger.info("Training %s...", name)
        pipe.fit(X_train, y_train)
        raw_preds = np.asarray(pipe.predict(X_test), dtype=float)
        # Guard strictly against non-finite or negative predictions in USD space
        preds = np.clip(np.nan_to_num(raw_preds, nan=float(y_train.median())), 0.0, 1_500_000.0)
        metrics = compute_regression_metrics(y_test, preds)
        logger.info("  %s -> MAE=%.2f | RMSE=%.2f | R2=%.4f", name, metrics["mae"], metrics["rmse"], metrics["r2"])
        eval_rows.append(
            {
                "model": name,
                **metrics,
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "currency": currency,
            }
        )
        predictions[name] = preds
        fitted[name] = pipe

    comp_df = compare_models_table(eval_rows)
    non_baseline = comp_df.loc[comp_df["model"] != "Median Baseline"]
    best_name = str(non_baseline.iloc[0]["model"])
    best_pipe = fitted[best_name]

    test_pred_df = pd.DataFrame(
        {
            "title_text": X_test["title_text"].values,
            "country_cat": X_test["country_cat"].values,
            "experience_level": X_test["experience_level"].values,
            "actual_salary": y_test.values,
            "predicted_salary": np.round(predictions[best_name], 2),
            "residual": np.round(y_test.values - predictions[best_name], 2),
        }
    )

    saved_path = None
    if save_best:
        bundle = {
            "pipeline": best_pipe,
            "model_name": best_name,
            "currency": currency,
            "period": "annualized",
            "source_key": source_key,
            "features": list(X.columns),
            "metrics": non_baseline.iloc[0].to_dict(),
            "comparison": eval_rows,
            "split_strategy": "GroupShuffleSplit(company_name, 80/20)",
        }
        saved_path = save_artifact(bundle, artifact_name)

    return {
        "status": "trained",
        "metadata": {
            **meta,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_companies": int(groups.iloc[train_idx].nunique()),
            "test_companies": int(groups.iloc[test_idx].nunique()),
            "split_strategy": "GroupShuffleSplit by company_name (80/20)",
            "target_transform": "log1p / expm1 (evaluated in original currency)",
        },
        "model_comparison": comp_df,
        "best_model_name": best_name,
        "best_pipeline": best_pipe,
        "test_predictions": test_pred_df,
        "saved_path": str(saved_path) if saved_path else None,
    }
