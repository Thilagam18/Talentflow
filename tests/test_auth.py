"""Security and functional tests for TalentFlow AI authentication."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.auth.auth_manager import (  # noqa: E402
    AuthManager,
    hash_password,
    make_guest_user,
    validate_email,
    validate_password_strength,
    verify_password,
)


def test_scrypt_hashing_and_salt_uniqueness() -> None:
    salt1, h1 = hash_password("StrongPass123")
    salt2, h2 = hash_password("StrongPass123")
    assert salt1 != salt2
    assert h1 != h2
    assert verify_password("StrongPass123", salt1, h1) is True
    assert verify_password("WrongPass123", salt1, h1) is False


def test_validation_helpers() -> None:
    assert validate_email("student@college.edu") is True
    assert validate_email("bad-email") is False
    ok, _ = validate_password_strength("short1")
    assert ok is False
    ok, _ = validate_password_strength("onlyletters")
    assert ok is False
    ok, _ = validate_password_strength("ValidPass1")
    assert ok is True


def test_register_authenticate_and_save_preferences(tmp_path: Path) -> None:
    db_file = tmp_path / "test_users.db"
    auth = AuthManager(db_path=db_file)

    # Validation failures
    ok, _, _ = auth.register_user("A", "a@b.com", "ValidPass1", "ValidPass1")
    assert ok is False
    ok, _, _ = auth.register_user("Alice Dev", "alice@example.com", "ValidPass1", "Mismatch1")
    assert ok is False

    # Successful registration
    ok, _, user = auth.register_user("Alice Dev", "Alice@Example.com", "ValidPass1", "ValidPass1", role="Student")
    assert ok is True and user is not None
    assert user["email"] == "alice@example.com"
    assert "password_hash" not in user
    assert user["is_guest"] is False

    # Duplicate email blocked
    ok, _, _ = auth.register_user("Alice Two", "alice@example.com", "ValidPass2", "ValidPass2")
    assert ok is False

    # Login checks
    ok, _, _ = auth.authenticate_user("alice@example.com", "WrongPass9")
    assert ok is False
    ok, _, logged_in = auth.authenticate_user("alice@example.com", "ValidPass1")
    assert ok is True and logged_in is not None

    # Preference persistence across login
    assert auth.save_user_preferences(
        int(logged_in["user_id"]),
        skills=["Python", "SQL", "Power BI"],
        target_role="Data Analyst",
        experience_lvl="Entry",
    ) is True
    ok, _, reloaded = auth.authenticate_user("alice@example.com", "ValidPass1")
    assert ok is True and reloaded is not None
    assert set(reloaded["saved_skills"]) == {"Python", "SQL", "Power BI"}
    assert reloaded["target_role"] == "Data Analyst"


def test_guest_profile() -> None:
    guest = make_guest_user()
    assert guest["is_guest"] is True
    assert guest["user_id"] is None
    assert guest["role"] == "Guest"
