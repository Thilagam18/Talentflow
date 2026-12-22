"""Polished SaaS split-screen login, sign-up, guest entry, and sidebar account UI."""

from __future__ import annotations

import time
from html import escape
from typing import Dict

import streamlit as st

import config
from src.auth.auth_manager import AuthManager, get_valid_roles, make_guest_user

_MAX_FAILED_ATTEMPTS = 5
_LOCKOUT_SECONDS = 30


def get_auth_manager() -> AuthManager:
    if "auth_manager" not in st.session_state:
        st.session_state["auth_manager"] = AuthManager()
    return st.session_state["auth_manager"]


def get_current_user() -> Dict[str, object] | None:
    return st.session_state.get("auth_user")


def is_authenticated() -> bool:
    return isinstance(get_current_user(), dict)


def _initials(full_name: str) -> str:
    parts = [p for p in str(full_name or "U").strip().split() if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[-1][0]).upper()
    return parts[0][:2].upper() if parts else "U"


def _set_authenticated_user(user: Dict[str, object]) -> None:
    st.session_state["auth_user"] = user
    st.session_state["auth_failed_attempts"] = 0
    st.session_state["auth_lockout_until"] = 0.0
    # Hydrate saved profile into Skill Gap Analyzer / Recommendations state
    saved_skills = user.get("saved_skills") or []
    if saved_skills and "user_profile" not in st.session_state:
        from src.recommendations.skill_gap import UserSkillProfile

        st.session_state["user_profile"] = UserSkillProfile(
            technical_skills=list(saved_skills),
            experience_level=user.get("experience_lvl"),
            preferred_role_or_domain=user.get("target_role"),
        )
        if user.get("target_role"):
            st.session_state["target_role"] = user["target_role"]


def sign_out() -> None:
    for key in ("auth_user", "user_profile", "target_role", "last_gap_result", "last_recs_df", "last_roadmap_df"):
        st.session_state.pop(key, None)


def render_login_screen() -> None:
    """Render the executive SaaS split-screen authentication experience."""
    auth = get_auth_manager()
    st.session_state.setdefault("auth_failed_attempts", 0)
    st.session_state.setdefault("auth_lockout_until", 0.0)

    # Extra spacing for balanced vertical centering
    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    col_hero, col_spacer, col_card = st.columns([1.22, 0.1, 0.95], gap="medium")

    with col_hero:
        st.markdown(
            f"""
            <div class="tf-auth-hero">
                <div class="tf-auth-pill">WORKFORCE INTELLIGENCE PLATFORM · v{escape(config.APP_VERSION)}</div>
                <h1 class="tf-auth-hero-title">
                    Decision-ready global labor &amp; skill intelligence.
                </h1>
                <p class="tf-auth-hero-desc">
                    Explore verified multi-ATS job postings, benchmark single-currency
                    compensation, map skill gaps against O*NET 31.1, and export executive
                    PDF briefings — with zero fabricated data.
                </p>
                <div class="tf-auth-metrics">
                    <div class="tf-auth-metric">
                        <div class="tf-auth-metric-val">406,294</div>
                        <div class="tf-auth-metric-lbl">Cleaned Job Postings</div>
                    </div>
                    <div class="tf-auth-metric">
                        <div class="tf-auth-metric-val">61</div>
                        <div class="tf-auth-metric-lbl">ISO-2 Countries</div>
                    </div>
                    <div class="tf-auth-metric">
                        <div class="tf-auth-metric-val">1,016</div>
                        <div class="tf-auth-metric-lbl">O*NET 31.1 Occupations</div>
                    </div>
                </div>
                <div class="tf-auth-features">
                    <div class="tf-auth-feat">✓ <span><strong>Evidence-Based Analytics:</strong> CC BY 4.0 &amp; ODbL 1.0 provenance built in.</span></div>
                    <div class="tf-auth-feat">✓ <span><strong>Leakage-Free ML:</strong> Employer-grouped salary estimator &amp; K-Means role clusters.</span></div>
                    <div class="tf-auth-feat">✓ <span><strong>Explainable Guidance:</strong> Transparent skill overlap &amp; prioritized roadmaps.</span></div>
                </div>
                <div class="tf-auth-trust">
                    <span>scrypt Password Hashing</span>
                    <span>·</span>
                    <span>Honest Forecast Gating</span>
                    <span>·</span>
                    <span>ReportLab Vector PDFs</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_card:
        st.markdown(
            """
            <div class="tf-auth-card-head">
                <p class="tf-auth-card-title">Welcome to TalentFlow AI</p>
                <p class="tf-auth-card-sub">Sign in to access your workspace, or continue as a guest.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        lock_until = float(st.session_state.get("auth_lockout_until", 0.0))
        now = time.time()
        locked = now < lock_until
        if locked:
            wait_s = int(lock_until - now) + 1
            st.error(f"Too many failed attempts. Please wait {wait_s}s before retrying.")

        tab_in, tab_up = st.tabs(["Sign In", "Create Account"])

        with tab_in:
            with st.form("tf_login_form", clear_on_submit=False):
                email = st.text_input("Email address", placeholder="you@university.edu")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submit_login = st.form_submit_button(
                    "Sign In to Workspace",
                    type="primary",
                    width="stretch",
                    disabled=locked,
                )
            if submit_login and not locked:
                ok, msg, user = auth.authenticate_user(email, password)
                if ok and user:
                    _set_authenticated_user(user)
                    st.rerun()
                else:
                    attempts = int(st.session_state.get("auth_failed_attempts", 0)) + 1
                    st.session_state["auth_failed_attempts"] = attempts
                    if attempts >= _MAX_FAILED_ATTEMPTS:
                        st.session_state["auth_lockout_until"] = time.time() + _LOCKOUT_SECONDS
                        st.session_state["auth_failed_attempts"] = 0
                    st.error(msg)

        with tab_up:
            with st.form("tf_signup_form", clear_on_submit=False):
                full_name = st.text_input("Full name", placeholder="e.g., Ananya Sharma")
                su_email = st.text_input("Email address", placeholder="you@university.edu", key="su_email")
                su_role = st.selectbox("Your role", options=list(get_valid_roles()), index=0)
                c1, c2 = st.columns(2)
                su_pw = c1.text_input("Password", type="password", placeholder="8+ chars, letters & numbers", key="su_pw")
                su_pw2 = c2.text_input("Confirm password", type="password", placeholder="Repeat password", key="su_pw2")
                submit_signup = st.form_submit_button(
                    "Create Free Account",
                    type="primary",
                    width="stretch",
                )
            if submit_signup:
                ok, msg, user = auth.register_user(full_name, su_email, su_pw, su_pw2, role=su_role)
                if ok and user:
                    _set_authenticated_user(user)
                    st.success("Account created! Loading your workspace...")
                    st.rerun()
                else:
                    st.error(msg)

        st.markdown("<div class='tf-auth-divider'><span>or</span></div>", unsafe_allow_html=True)
        if st.button("Continue as Guest Explorer", width="stretch"):
            _set_authenticated_user(make_guest_user())
            st.rerun()

        st.markdown(
            "<p class='tf-auth-footnote'>Local accounts are hashed with salted "
            "<code>scrypt</code> inside <code>data/users.db</code> (git-ignored). "
            "Guest sessions store nothing on disk.</p>",
            unsafe_allow_html=True,
        )


def render_sidebar_user_card() -> None:
    """Render compact SaaS user avatar card with Sign Out action inside sidebar."""
    user = get_current_user()
    if not user:
        return
    name = str(user.get("full_name", "User"))
    role = str(user.get("role", "Guest"))
    is_guest = bool(user.get("is_guest", False))
    badge_cls = "tf-role-guest" if is_guest else "tf-role-member"
    init = _initials(name)

    st.sidebar.markdown(
        f"""
        <div class="tf-user-card">
            <div class="tf-avatar">{escape(init)}</div>
            <div class="tf-user-meta">
                <div class="tf-user-name">{escape(name)}</div>
                <span class="tf-role-chip {badge_cls}">{escape(role)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    btn_label = "Sign In / Switch Account" if is_guest else "Sign Out"
    if st.sidebar.button(btn_label, key="tf_sidebar_signout", width="stretch"):
        sign_out()
        st.rerun()
