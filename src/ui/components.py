"""Reusable SaaS-style UI components for TalentFlow AI."""

from __future__ import annotations

from html import escape
from typing import Sequence

import streamlit as st

import config


def render_sidebar_branding() -> None:
    """Render minimal brand header with gradient mark inside the sidebar."""
    st.sidebar.markdown(
        f"""
        <div class="tf-brand">
            <div class="tf-brand-row">
                <span class="tf-brand-mark">TF</span>
                <p class="tf-brand-title">{escape(config.APP_NAME)}</p>
            </div>
            <p class="tf-brand-sub">{escape(config.APP_TAGLINE)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_footer() -> None:
    """Render live storage backend and saved-model status metadata in the sidebar."""
    from src.ui.data_service import get_storage_mode

    saved_models_dir = config.BASE_DIR / "saved_models"
    model_count = (
        len(list(saved_models_dir.glob("*.joblib"))) if saved_models_dir.exists() else 0
    )
    db_status = get_storage_mode()
    ml_status = f"{model_count} saved model(s)" if model_count else "Download/train needed"
    st.sidebar.markdown(
        f"""
        <div class="tf-sidebar-meta">
            <div><strong>Version:</strong> {escape(config.APP_VERSION)}</div>
            <div><strong>Storage:</strong> {escape(db_status)}</div>
            <div><strong>ML Artifacts:</strong> {escape(ml_status)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    status_label: str = "Live Data",
    status_variant: str = "ready",
) -> None:
    """Render a consistent top-of-page title header with a subtle status pill."""
    variant_class = {
        "pending": "tf-badge-pending",
        "info": "tf-badge-info",
        "ready": "tf-badge-ready",
    }.get(status_variant, "tf-badge-ready")

    st.markdown(
        f"""
        <div class="tf-page-header">
            <div>
                <p class="tf-eyebrow">{escape(eyebrow)}</p>
                <h1 class="tf-page-title">{escape(title)}</h1>
                <p class="tf-page-subtitle">{escape(subtitle)}</p>
            </div>
            <span class="tf-badge {variant_class}">{escape(status_label)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: Sequence[tuple[str, str, str]]) -> None:
    """Render a responsive row of crisp SaaS KPI cards."""
    if not items:
        return
    columns = st.columns(len(items), gap="medium")
    for col, (label, value, meta) in zip(columns, items):
        with col:
            st.markdown(
                f"""
                <div class="tf-kpi-card">
                    <p class="tf-kpi-label">{escape(label)}</p>
                    <p class="tf-kpi-value">{escape(value)}</p>
                    <p class="tf-kpi-meta">{escape(meta)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_empty_state(title: str, description: str) -> None:
    """Render an honest empty-state notice."""
    st.markdown(
        f"""
        <div class="tf-empty-state">
            <p class="tf-empty-title">{escape(title)}</p>
            <p class="tf-empty-desc">{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_card(title: str, body_html: str) -> None:
    """Render a white bordered content panel."""
    st.markdown(
        f"""
        <div class="tf-panel">
            <p class="tf-panel-title">{escape(title)}</p>
            {body_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_module_scaffold(
    *,
    eyebrow: str,
    title: str,
    subtitle: str,
    kpis: Sequence[tuple[str, str, str]],
    planned_capabilities: Sequence[str],
    required_inputs: Sequence[str],
    empty_title: str = "Awaiting Dataset Ingestion & Module Implementation",
    empty_description: str = (
        "This module is wired into the TalentFlow AI architecture as a placeholder "
        "scaffold. No synthetic data, mock statistics, or placeholder predictions "
        "are displayed."
    ),
) -> None:
    """Retained scaffold helper for backward compatibility."""
    render_page_header(
        eyebrow=eyebrow,
        title=title,
        subtitle=subtitle,
        status_label="Planned Module",
        status_variant="pending",
    )
    render_kpi_row(kpis)
    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        capabilities_html = "".join(f"<li>{escape(item)}</li>" for item in planned_capabilities)
        render_section_card("Planned Capabilities", f"<ul class='tf-panel-list'>{capabilities_html}</ul>")
    with col_right:
        inputs_html = "".join(f"<li>{escape(item)}</li>" for item in required_inputs)
        render_section_card("Required Data & Dependencies", f"<ul class='tf-panel-list'>{inputs_html}</ul>")
    render_empty_state(title=empty_title, description=empty_description)
