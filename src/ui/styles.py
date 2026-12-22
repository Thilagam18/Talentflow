"""Page configuration and cached single-source stylesheet injection."""

from __future__ import annotations

import streamlit as st

import config


@st.cache_data(ttl=3600, show_spinner=False)
def _load_css_text(path_str: str, mtime_ns: int) -> str:
    """Read stylesheet once per file revision to avoid repeated disk I/O."""
    _ = mtime_ns
    return config.STYLES_PATH.read_text(encoding="utf-8")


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
    """Inject the cached SaaS CSS stylesheet with zero blocking font imports."""
    if not config.STYLES_PATH.exists():
        return
    mtime_ns = config.STYLES_PATH.stat().st_mtime_ns
    css = _load_css_text(str(config.STYLES_PATH), mtime_ns)
    st.html(f"<style>{css}</style>")
