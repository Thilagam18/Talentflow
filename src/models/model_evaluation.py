"""Centralized ML evaluation metrics and Plotly diagnostic visualizations.

Keeps metric calculations honest and clearly distinguishes observed historical
values from model-generated predictions and cluster assignments.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)

import config
from src.analytics.chart_builder import _apply_saas_layout, _empty_figure


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> Dict[str, float]:
    """Compute honest regression metrics in the original target scale."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))
    med_ae = float(np.median(np.abs(yt - yp)))
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "median_ae": round(med_ae, 2),
    }


def compute_clustering_metrics(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    sample_size: int = 8000,
    random_state: int = 42,
) -> Dict[str, float]:
    """Compute internal clustering quality metrics (reproducible subsample for silhouette)."""
    n_labels = len(np.unique(labels))
    if n_labels < 2:
        return {"silhouette_score": -1.0, "calinski_harabasz": 0.0, "davies_bouldin": 0.0}
    eff_sample = min(sample_size, len(features))
    sil = float(
        silhouette_score(
            features, labels, sample_size=eff_sample, random_state=random_state
        )
    )
    ch = float(calinski_harabasz_score(features, labels))
    db = float(davies_bouldin_score(features, labels))
    return {
        "silhouette_score": round(sil, 4),
        "calinski_harabasz": round(ch, 2),
        "davies_bouldin": round(db, 4),
    }


def compare_models_table(results: List[Dict[str, object]]) -> pd.DataFrame:
    """Create a sorted comparison DataFrame from model evaluation dictionaries."""
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame(results)
    sort_col = "rmse" if "rmse" in df.columns else df.columns[0]
    ascending = sort_col in {"rmse", "mae", "davies_bouldin"}
    return df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)


# ---------------------------------------------------------------------------
# ML Plotly Visualizations (clearly separating observed vs. predicted data)
# ---------------------------------------------------------------------------
def plot_actual_vs_predicted(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    title: str,
    *,
    unit_label: str = "USD",
    max_points: int = 2500,
    height: int = 440,
) -> go.Figure:
    """Scatter plot comparing actual observed values against model predictions."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0:
        return _empty_figure(title)

    if len(yt) > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(yt), size=max_points, replace=False)
        yt_plot, yp_plot = yt[idx], yp[idx]
    else:
        yt_plot, yp_plot = yt, yp

    lo = float(min(yt_plot.min(), yp_plot.min()))
    hi = float(max(yt_plot.max(), yp_plot.max()))

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=yt_plot,
            y=yp_plot,
            mode="markers",
            name="Test observations",
            marker=dict(color=config.COLOR_PALETTE["accent"], size=4, opacity=0.45),
            hovertemplate=(
                f"Actual: {unit_label} %{{x:,.0f}}<br>"
                f"Predicted: {unit_label} %{{y:,.0f}}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Perfect prediction (y = x)",
            line=dict(color=config.COLOR_PALETTE["secondary"], width=2, dash="dash"),
        )
    )
    fig.update_xaxes(title_text=f"Observed Actual ({unit_label})")
    fig.update_yaxes(title_text=f"Model Predicted ({unit_label})")
    return _apply_saas_layout(
        fig,
        title=title,
        subtitle=f"Showing {len(yt_plot):,} held-out test records (dashed line = ideal fit)",
        height=height,
    )


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    metric_col: str,
    title: str,
    *,
    label_col: str = "model",
    subtitle: Optional[str] = None,
    height: int = 380,
) -> go.Figure:
    """Bar chart comparing evaluation metrics across candidate models."""
    if comparison_df.empty or metric_col not in comparison_df.columns:
        return _empty_figure(title)
    fig = px.bar(
        comparison_df,
        x=label_col,
        y=metric_col,
        text_auto=".3s",
        color=label_col,
        color_discrete_sequence=list(config.CHART_SEQUENCE),
    )
    fig.update_traces(showlegend=False, marker_line_width=0)
    fig.update_xaxes(title_text="Model")
    fig.update_yaxes(title_text=metric_col.upper())
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def plot_demand_forecast(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    title: str,
    *,
    subtitle: Optional[str] = None,
    height: int = 420,
) -> go.Figure:
    """Plot observed historical series distinctly from forecast & uncertainty band."""
    if history_df.empty and forecast_df.empty:
        return _empty_figure(title, "Forecasting blocked: insufficient historical monthly data.")
    fig = go.Figure()
    if not history_df.empty:
        fig.add_trace(
            go.Scatter(
                x=history_df["period"],
                y=history_df["posting_count"],
                mode="lines+markers",
                name="Observed Historical Postings",
                line=dict(color=config.COLOR_PALETTE["primary"], width=2.3),
            )
        )
    if not forecast_df.empty:
        fig.add_trace(
            go.Scatter(
                x=forecast_df["period"],
                y=forecast_df["predicted_count"],
                mode="lines+markers",
                name="Model Forecast",
                line=dict(color=config.COLOR_PALETTE["accent"], width=2.2, dash="dash"),
            )
        )
        if {"lower_bound", "upper_bound"}.issubset(forecast_df.columns):
            fig.add_trace(
                go.Scatter(
                    x=list(forecast_df["period"]) + list(forecast_df["period"])[::-1],
                    y=list(forecast_df["upper_bound"]) + list(forecast_df["lower_bound"])[::-1],
                    fill="toself",
                    fillcolor="rgba(37, 99, 235, 0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="Residual uncertainty band (±1.96 RMSE)",
                )
            )
    fig.update_xaxes(title_text="Month")
    fig.update_yaxes(title_text="Job-Posting Count")
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def plot_job_clusters(
    projected_df: pd.DataFrame,
    title: str,
    *,
    subtitle: Optional[str] = None,
    max_points: int = 4000,
    height: int = 500,
) -> go.Figure:
    """2D PCA projection scatter plot colored by discovered K-Means cluster."""
    needed = {"pc1", "pc2", "cluster_label"}
    if projected_df.empty or not needed.issubset(projected_df.columns):
        return _empty_figure(title)
    plot_df = (
        projected_df.sample(n=max_points, random_state=42)
        if len(projected_df) > max_points
        else projected_df
    )
    hover_col = "normalized_title" if "normalized_title" in plot_df.columns else None
    fig = px.scatter(
        plot_df,
        x="pc1",
        y="pc2",
        color="cluster_label",
        hover_name=hover_col,
        opacity=0.65,
        color_discrete_sequence=list(config.CHART_SEQUENCE) + ["#14B8A6", "#F97316", "#8B5CF6", "#EC4899"],
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_xaxes(title_text="PCA Component 1")
    fig.update_yaxes(title_text="PCA Component 2")
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def plot_cluster_skill_heatmap(
    matrix_df: pd.DataFrame,
    title: str,
    *,
    subtitle: Optional[str] = None,
    height: int = 460,
) -> go.Figure:
    """Heatmap of top skill prevalence (%) across discovered job-role clusters."""
    if matrix_df.empty:
        return _empty_figure(title)
    fig = go.Figure(
        go.Heatmap(
            z=matrix_df.values,
            x=list(matrix_df.columns),
            y=list(matrix_df.index),
            colorscale=[[0, "#F8FAFC"], [0.4, "#93C5FD"], [1.0, "#1D4ED8"]],
            hovertemplate="<b>%{y}</b> × <b>%{x}</b><br>Cluster Share: %{z:.1f}%<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Skill", tickangle=-35)
    fig.update_yaxes(title_text="Cluster", autorange="reversed")
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)
