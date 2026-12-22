"""Main Streamlit entry point for TalentFlow AI.

Handles SaaS authentication (Sign In / Create Account / Guest Explorer),
global light-theme design system injection, sidebar branding, user profile card,
and multipage navigation across all seven intelligence modules.
"""

from __future__ import annotations

from collections import defaultdict

import streamlit as st

import config
from src.auth import is_authenticated, render_login_screen, render_sidebar_user_card
from src.ui.components import render_sidebar_branding, render_sidebar_footer
from src.ui.styles import apply_global_styles, configure_page


def build_navigation() -> dict[str, list[st.Page]]:
    """Construct grouped Streamlit navigation pages from project metadata."""
    grouped: dict[str, list[st.Page]] = defaultdict(list)
    for index, spec in enumerate(config.MODULE_PAGES):
        page_path = config.BASE_DIR / spec.file_path
        page = st.Page(
            str(page_path),
            title=spec.title,
            icon=spec.icon,
            url_path=spec.page_id.replace("_", "-"),
            default=(index == 0),
        )
        grouped[spec.section].append(page)
    return dict(grouped)


def _hide_sidebar_on_auth() -> None:
    st.markdown(
        "<style>[data-testid='stSidebar'], [data-testid='collapsedControl'] { display: none !important; }</style>",
        unsafe_allow_html=True,
    )


def main() -> None:
    """Initialize layout, enforce login gate, and render the active module."""
    config.ensure_directories()
    configure_page()
    apply_global_styles()

    if not is_authenticated():
        _hide_sidebar_on_auth()
        render_login_screen()
        return

    render_sidebar_branding()
    navigation = st.navigation(build_navigation(), position="sidebar")
    render_sidebar_user_card()
    render_sidebar_footer()

    navigation.run()


if __name__ == "__main__":
    main()
