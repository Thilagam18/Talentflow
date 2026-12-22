"""Page configuration and stylesheet injection helpers."""

from __future__ import annotations

import streamlit as st

import config


def configure_page(page_title: str | None = None, page_icon: str = ":material/analytics:") -> None:
    """Apply consistent Streamlit page settings."""
    title = f"{page_title} · {config.APP_NAME}" if page_title else config.APP_NAME
    st.set_page_config(
        page_title=title,
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )


def apply_global_styles() -> None:
    """Load and inject the single-source SaaS CSS stylesheet."""
    if not config.STYLES_PATH.exists():
        return
    css = config.STYLES_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
