"""Feasibility-gated employment & skill demand forecasting pipeline.

Strict methodological guarantees:
1. Checks longitudinal data sufficiency BEFORE training any model.
2. Uses chronological train/test splits ONLY (never random shuffling).
3. Evaluates Linear Regression, Random Forest Regressor, and Gradient Boosting
   Regressor against a naive persistence baseline.
4. On single-snapshot datasets (such as Task 2's NextGig-Rocks and HeadcountLabs),
   blocks forecast generation cleanly and reports empirical reasons — zero
   fabricated historical points or misleading future projections.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

import config
from src.models.model_evaluation import compare_models_table, compute_regression_metrics

logger = logging.getLogger(__name__)


def build_monthly_series(
    jobs_df: pd.DataFrame,
    *,
    source_key: Optional[str] = None,
    role: Optional[str] = None,
    country: Optional[str] = None,
    skill_job_ids: Optional[set[str]] = None,
) -> pd.DataFrame:
    """Aggregate actual dated job postings into a chronological monthly series."""
    if jobs_df.empty or "year_month" not in jobs_df.columns:
        return pd.DataFrame(columns=["period", "posting_count"])

    df = jobs_df.loc[jobs_df["year_month"].notna()].copy()
    if source_key is not None and "source_key" in df.columns:
        df = df.loc[df["source_key"] == source_key]
    if role is not None and "normalized_title" in df.columns:
        df = df.loc[df["normalized_title"].str.lower() == role.lower()]
    if country is not None and "country" in df.columns:
        df = df.loc[df["country"] == country]
    if skill_job_ids is not None and "job_id" in df.columns:
        df = df.loc[df["job_id"].isin(skill_job_ids)]

    if df.empty:
        return pd.DataFrame(columns=["period", "posting_count"])

    series = (
        df.groupby("year_month", as_index=False)
        .size()
        .rename(columns={"year_month": "period", "size": "posting_count"})
        .sort_values("period")
        .reset_index(drop=True)
    )
    return series


def check_series_feasibility(
    series_df: pd.DataFrame,
    *,
    min_months: int = config.MIN_FORECAST_MONTHS,
    max_dominant_share_pct: float = 50.0,
    monthly_eligibility_df: Optional[pd.DataFrame] = None,
    source_key: Optional[str] = None,
) -> Dict[str, object]:
    """Validate whether a monthly posting series supports unbiased forecasting."""
    if series_df.empty:
        return {
            "feasible": False,
            "months_count": 0,
            "dominant_month": None,
            "dominant_share_pct": 0.0,
            "reason": "No dated monthly observations exist for the selected slice.",
        }

    total = float(series_df["posting_count"].sum())
    idx_max = int(series_df["posting_count"].idxmax())
    dom_month = str(series_df.loc[idx_max, "period"])
    dom_share = round(float(series_df.loc[idx_max, "posting_count"] / total * 100), 2) if total else 0.0

    # Respect explicit upstream snapshot / survivorship-bias flags
    if monthly_eligibility_df is not None and not monthly_eligibility_df.empty and "forecast_eligible" in monthly_eligibility_df.columns:
        sub = monthly_eligibility_df
        if source_key is not None and "source_key" in sub.columns:
            sub = sub.loc[sub["source_key"] == source_key]
        if not sub.empty and int(sub["forecast_eligible"].sum()) == 0:
            reason = (
                str(sub["ineligibility_reason"].iloc[0])
                if "ineligibility_reason" in sub.columns
                else "Marked forecast-ineligible due to snapshot / survivorship bias."
            )
            return {
                "feasible": False,
                "months_count": int(len(series_df)),
                "dominant_month": dom_month,
                "dominant_share_pct": dom_share,
                "survivorship_bias_flag": True,
                "reason": reason,
            }

    if len(series_df) < min_months:
        return {
            "feasible": False,
            "months_count": int(len(series_df)),
            "dominant_month": dom_month,
            "dominant_share_pct": dom_share,
            "survivorship_bias_flag": False,
            "reason": (
                f"Only {len(series_df)} monthly period(s) available; minimum required "
                f"for chronological lag-based validation is {min_months}."
            ),
        }

    if dom_share > max_dominant_share_pct:
        return {
            "feasible": False,
            "months_count": int(len(series_df)),
            "dominant_month": dom_month,
            "dominant_share_pct": dom_share,
            "survivorship_bias_flag": True,
            "reason": (
                f"Snapshot concentration detected: {dom_month} holds {dom_share:.2f}% "
                f"of all dated postings (threshold: {max_dominant_share_pct:.0f}%)."
            ),
        }

    return {
        "feasible": True,
        "months_count": int(len(series_df)),
        "dominant_month": dom_month,
        "dominant_share_pct": dom_share,
        "survivorship_bias_flag": False,
        "reason": "Sufficient longitudinal monthly coverage for chronological evaluation.",
    }


def _make_lag_features(series_df: pd.DataFrame, n_lags: int = 3) -> pd.DataFrame:
    df = series_df.sort_values("period").copy().reset_index(drop=True)
    df["t_index"] = np.arange(len(df), dtype=float)
    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = df["posting_count"].shift(lag)
    df["rolling_mean_3"] = df["posting_count"].shift(1).rolling(3).mean()
    return df.dropna().reset_index(drop=True)


def run_demand_forecast(
    series_df: pd.DataFrame,
    *,
    horizon_months: int = 3,
    n_lags: int = 3,
    test_months: int = 3,
    min_months: int = config.MIN_FORECAST_MONTHS,
    monthly_eligibility_df: Optional[pd.DataFrame] = None,
    source_key: Optional[str] = None,
    allow_bypass_eligibility_for_unit_test: bool = False,
) -> Dict[str, object]:
    """Evaluate lag-based models chronologically and forecast if data suffices."""
    feasibility = check_series_feasibility(
        series_df,
        min_months=min_months,
        monthly_eligibility_df=None if allow_bypass_eligibility_for_unit_test else monthly_eligibility_df,
        source_key=source_key,
    )
    if not feasibility["feasible"]:
        return {
            "status": "blocked_insufficient_history",
            "forecast_generated": False,
            "feasibility": feasibility,
            "horizon_months": horizon_months,
            "history": series_df,
            "forecast": pd.DataFrame(),
            "model_comparison": pd.DataFrame(),
            "best_model": None,
            "limitations": [
                "Posting-volume forecasts require longitudinal monthly snapshots collected consistently over time.",
                "A single snapshot cannot distinguish real hiring trends from listing expiration / survivorship bias.",
                "Even with longitudinal data, job-posting volume is a proxy for recruitment activity, not guaranteed employment growth.",
            ],
        }

    feat_df = _make_lag_features(series_df, n_lags=n_lags)
    if len(feat_df) <= test_months + 2:
        return {
            "status": "blocked_insufficient_lag_rows",
            "forecast_generated": False,
            "feasibility": feasibility,
            "horizon_months": horizon_months,
            "history": series_df,
            "forecast": pd.DataFrame(),
            "model_comparison": pd.DataFrame(),
            "best_model": None,
            "limitations": ["Too few rows remain after lag feature creation for chronological evaluation."],
        }

    feature_cols = ["t_index"] + [f"lag_{i}" for i in range(1, n_lags + 1)] + ["rolling_mean_3"]
    # STRICT chronological split (no random shuffling)
    split_idx = len(feat_df) - test_months
    train_df = feat_df.iloc[:split_idx]
    test_df = feat_df.iloc[split_idx:]

    X_train, y_train = train_df[feature_cols], train_df["posting_count"].astype(float)
    X_test, y_test = test_df[feature_cols], test_df["posting_count"].astype(float)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, max_depth=6, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.05, random_state=42
        ),
    }

    eval_rows: List[Dict[str, object]] = []
    # Naive persistence baseline (predict previous month's count)
    naive_pred = test_df["lag_1"].values
    eval_rows.append(
        {
            "model": "Naive Persistence Baseline",
            **compute_regression_metrics(y_test, naive_pred),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
        }
    )

    fitted: Dict[str, object] = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_test), 0.0, None)
        metrics = compute_regression_metrics(y_test, preds)
        eval_rows.append(
            {
                "model": name,
                **metrics,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
            }
        )
        fitted[name] = model

    comp_df = compare_models_table(eval_rows)
    non_baseline = comp_df.loc[comp_df["model"] != "Naive Persistence Baseline"]
    best_name = str(non_baseline.iloc[0]["model"])
    best_rmse = float(non_baseline.iloc[0]["rmse"])

    # Refit best model on full feature history for forward recursive horizon
    best_model = fitted[best_name]
    best_model.fit(feat_df[feature_cols], feat_df["posting_count"].astype(float))

    hist_vals = series_df.sort_values("period")["posting_count"].astype(float).tolist()
    last_period = pd.Period(str(series_df.sort_values("period")["period"].iloc[-1]), freq="M")
    t_next = float(len(series_df))

    forecast_rows = []
    for step in range(1, horizon_months + 1):
        row_feats = {
            "t_index": t_next,
            **{f"lag_{lag}": hist_vals[-lag] for lag in range(1, n_lags + 1)},
            "rolling_mean_3": float(np.mean(hist_vals[-3:])),
        }
        pred = float(max(0.0, best_model.predict(pd.DataFrame([row_feats]))[0]))
        spread = 1.96 * best_rmse * np.sqrt(step)
        next_p = str(last_period + step)
        forecast_rows.append(
            {
                "period": next_p,
                "predicted_count": round(pred, 1),
                "lower_bound": round(max(0.0, pred - spread), 1),
                "upper_bound": round(pred + spread, 1),
            }
        )
        hist_vals.append(pred)
        t_next += 1.0

    return {
        "status": "forecast_generated",
        "forecast_generated": True,
        "feasibility": feasibility,
        "horizon_months": horizon_months,
        "history": series_df.sort_values("period").reset_index(drop=True),
        "forecast": pd.DataFrame(forecast_rows),
        "model_comparison": comp_df,
        "best_model": best_name,
        "limitations": [
            "Recursive multi-step forecasts accumulate error over longer horizons.",
            "Forecasts reflect historical job-posting counts, not guaranteed employment growth.",
        ],
    }
