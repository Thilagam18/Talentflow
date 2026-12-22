"""Authentication and user-account management for TalentFlow AI."""

from src.auth.auth_manager import AuthManager, make_guest_user
from src.auth.auth_ui import (
    get_auth_manager,
    get_current_user,
    is_authenticated,
    render_login_screen,
    render_sidebar_user_card,
    sign_out,
)

__all__ = [
    "AuthManager",
    "get_auth_manager",
    "get_current_user",
    "is_authenticated",
    "make_guest_user",
    "render_login_screen",
    "render_sidebar_user_card",
    "sign_out",
]
