"""Unit and integration tests for TalentFlow AI ML pipelines & diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.models import (  # noqa: E402
    demand_forecasting,
    job_clustering,
    model_evaluation,
    model_preprocessing,
    salary_prediction,
)

PROC = config.PROCESSED_DATA_DIR


@pytest.fixture(scope="module")
def ml_data() -> dict[str, pd.DataFrame]:
    needed = ["jobs", "salary_records", "monthly_demand"]
    if any(not (PROC / f"{name}.parquet").exists() for name in needed):
        pytest.skip("Processed parquet files missing.")
    return {name: pd.read_parquet(PROC / f"{name}.parquet") for name in needed}


def test_real_forecast_is_blocked_by_feasibility_gate(ml_data: dict[str, pd.DataFrame]) -> None:
    jobs = ml_data["jobs"]
    monthly = ml_data["monthly_demand"]
    for sk in ("multi_ats_job_postings", "headcountlabs_subset"):
        series = demand_forecasting.build_monthly_series(jobs, source_key=sk)
        res = demand_forecasting.run_demand_forecast(
            series, monthly_eligibility_df=monthly, source_key=sk
        )
        assert res["forecast_generated"] is False
        assert res["status"] == "blocked_insufficient_history"
        assert res["forecast"].empty
        fig = model_evaluation.plot_demand_forecast(res["history"], res["forecast"], "Blocked Test")
        assert isinstance(fig, go.Figure)


def test_chronological_forecast_logic_only() -> None:
    """Verify lag-feature forecasting logic works when longitudinal data IS eligible.

    NOTE: Synthetic series used strictly inside this unit test to verify code path.
    """
    periods = pd.period_range("2024-01", periods=24, freq="M").astype(str)
    counts = [100 + 5 * i for i in range(24)]
    test_series = pd.DataFrame({"period": periods, "posting_count": counts})
    res = demand_forecasting.run_demand_forecast(
        test_series,
        horizon_months=3,
        test_months=4,
        allow_bypass_eligibility_for_unit_test=True,
    )
    assert res["forecast_generated"] is True
    assert len(res["forecast"]) == 3
    assert set(res["model_comparison"]["model"]) >= {
        "Naive Persistence Baseline",
        "Linear Regression",
        "Random Forest Regressor",
        "Gradient Boosting Regressor",
    }
    assert (res["forecast"]["lower_bound"] <= res["forecast"]["predicted_count"]).all()
    assert (res["forecast"]["predicted_count"] <= res["forecast"]["upper_bound"]).all()
    fig = model_evaluation.plot_demand_forecast(res["history"], res["forecast"], "Forecast Test")
    assert len(fig.data) == 3  # history + forecast + uncertainty band


def test_salary_dataset_and_group_split_no_leakage(ml_data: dict[str, pd.DataFrame]) -> None:
    X, y, groups, meta = model_preprocessing.prepare_salary_dataset(
        ml_data["jobs"],
        ml_data["salary_records"],
        currency="USD",
        source_key="multi_ats_job_postings",
    )
    assert meta["sufficient"] is True
    assert len(X) == len(y) == len(groups)
    assert y.min() >= 1_000.0 and y.max() <= 1_000_000.0

    # Verify GroupShuffleSplit has zero employer overlap
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, te = next(splitter.split(X, y, groups=groups))
    assert set(groups.iloc[tr]).isdisjoint(set(groups.iloc[te]))

    # Insufficient data gate check
    _, _, _, bad_meta = model_preprocessing.prepare_salary_dataset(
        ml_data["jobs"], ml_data["salary_records"], currency="ZZZ", min_records=100
    )
    assert bad_meta["sufficient"] is False


def test_salary_saved_artifact_and_clustering_artifact() -> None:
    sal_path = model_preprocessing.SAVED_MODELS_DIR / "salary_predictor_usd.joblib"
    if sal_path.exists():
        bundle = model_preprocessing.load_artifact("salary_predictor_usd.joblib")
        sample = pd.DataFrame(
            [
                {
                    "title_text": "senior software engineer",
                    "skills_text": "Python | Amazon Web Services | SQL",
                    "skill_count": 3.0,
                    "country_cat": "United States",
                    "experience_level": "Senior",
                    "employment_type": "Full-time",
                    "work_model": "Remote",
                }
            ]
        )
        pred = float(bundle["pipeline"].predict(sample)[0])
        assert np.isfinite(pred) and pred > 0
        fig_comp = model_evaluation.plot_model_comparison(
            pd.DataFrame(bundle["comparison"]), "rmse", "Salary Model RMSE"
        )
        assert isinstance(fig_comp, go.Figure)

    clus_path = model_preprocessing.SAVED_MODELS_DIR / "job_role_clustering.joblib"
    if clus_path.exists():
        cb = model_preprocessing.load_artifact("job_role_clustering.joblib")
        assert -1.0 <= float(cb["metrics"]["silhouette_score"]) <= 1.0
        assert cb["best_k"] >= 2
        feats = cb["text_pipeline"].transform(["software engineer Python SQL Docker"])
        cid = int(cb["kmeans"].predict(feats)[0])
        assert cid in cb["cluster_labels"]


def test_ml_plot_helpers_handle_empty_and_real() -> None:
    fig_empty = model_evaluation.plot_actual_vs_predicted([], [], "Empty AP")
    assert isinstance(fig_empty, go.Figure)
    fig_ap = model_evaluation.plot_actual_vs_predicted(
        [50000, 80000, 120000], [52000, 78000, 115000], "Test AP"
    )
    assert len(fig_ap.data) == 2

    fig_cl = model_evaluation.plot_job_clusters(
        pd.DataFrame(
            {
                "pc1": [0.1, -0.2],
                "pc2": [0.3, -0.1],
                "cluster_label": ["C0: Python", "C1: Retail"],
                "normalized_title": ["data engineer", "cashier"],
            }
        ),
        "Clusters",
    )
    assert isinstance(fig_cl, go.Figure)

    fig_hm = model_evaluation.plot_cluster_skill_heatmap(
        pd.DataFrame([[80.0, 10.0], [5.0, 75.0]], index=["C0", "C1"], columns=["Python", "POS"]),
        "Cluster Skills",
    )
    assert isinstance(fig_hm, go.Figure)
