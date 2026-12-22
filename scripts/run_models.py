"""Train, evaluate, and persist TalentFlow AI ML models on real processed data.

Usage (Windows PowerShell):
    .venv\\Scripts\\python.exe scripts\\run_models.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.models import (  # noqa: E402
    demand_forecasting,
    job_clustering,
    salary_prediction,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_models")


def main() -> None:
    proc = config.PROCESSED_DATA_DIR
    jobs = pd.read_parquet(proc / "jobs.parquet")
    salary = pd.read_parquet(proc / "salary_records.parquet")
    monthly = pd.read_parquet(proc / "monthly_demand.parquet")

    # 1. Demand Forecasting Feasibility Gate (real datasets)
    forecast_checks = {}
    for sk in ("multi_ats_job_postings", "headcountlabs_subset"):
        series = demand_forecasting.build_monthly_series(jobs, source_key=sk)
        res = demand_forecasting.run_demand_forecast(
            series,
            horizon_months=3,
            monthly_eligibility_df=monthly,
            source_key=sk,
        )
        forecast_checks[sk] = {
            "status": res["status"],
            "forecast_generated": res["forecast_generated"],
            "feasibility": res["feasibility"],
            "limitations": res["limitations"],
        }
        logger.info("Forecast check (%s): %s", sk, res["status"])

    # Also verify role & country sub-series are blocked
    se_series = demand_forecasting.build_monthly_series(
        jobs, source_key="headcountlabs_subset", role="software engineer"
    )
    se_res = demand_forecasting.run_demand_forecast(
        se_series, monthly_eligibility_df=monthly, source_key="headcountlabs_subset"
    )
    forecast_checks["role_software_engineer"] = {
        "status": se_res["status"],
        "forecast_generated": se_res["forecast_generated"],
        "feasibility": se_res["feasibility"],
    }

    # 2. Salary Prediction (USD, NextGig-Rocks rich-feature cohort, employer-grouped split)
    sal_res = salary_prediction.train_and_evaluate_salary_models(
        jobs,
        salary,
        currency="USD",
        source_key="multi_ats_job_postings",
        test_size=0.2,
        random_state=42,
        save_best=True,
        artifact_name="salary_predictor_usd.joblib",
    )

    # 3. Job-Role Clustering (TF-IDF + SVD + K-Means on skill-annotated postings)
    clus_res = job_clustering.train_job_clusters(
        jobs,
        source_key="multi_ats_job_postings",
        k_candidates=(6, 8, 10, 12),
        svd_components=30,
        max_rows=40_000,
        random_state=42,
        save_model=True,
        artifact_name="job_role_clustering.joblib",
    )

    # Save concise JSON evaluation summary (no huge point arrays)
    summary = {
        "demand_forecasting": forecast_checks,
        "salary_prediction": {
            "status": sal_res["status"],
            "metadata": sal_res["metadata"],
            "best_model_name": sal_res["best_model_name"],
            "saved_path": sal_res["saved_path"],
            "model_comparison": sal_res["model_comparison"].to_dict(orient="records"),
            "sample_predictions": sal_res["test_predictions"].head(10).to_dict(orient="records"),
        },
        "job_clustering": {
            "status": clus_res["status"],
            "records_clustered": clus_res["records_clustered"],
            "best_k": clus_res["best_k"],
            "best_metrics": clus_res["best_metrics"],
            "pca_explained_variance_pct": clus_res.get("pca_explained_variance_pct"),
            "saved_path": clus_res["saved_path"],
            "k_evaluation": clus_res["k_evaluation"].to_dict(orient="records"),
            "cluster_profiles": clus_res["cluster_profiles"].to_dict(orient="records"),
        },
    }

    out_path = config.BASE_DIR / "reports" / "ml_evaluation_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved ML evaluation summary to %s", out_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
