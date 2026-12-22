"""Secure local authentication using Python stdlib scrypt hashing and SQLite.

No external auth services or extra pip dependencies required.
- Per-user 16-byte random salt + memory-hard `hashlib.scrypt`
- Constant-time password comparison via `hmac.compare_digest`
- Parameterized SQLite queries (immune to SQL injection)
- Separate git-ignored `data/users.db` so account data is never committed
- Persists user role and saved skill preferences for signed-in accounts
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import config

logger = logging.getLogger(__name__)

USERS_DB_PATH: Path = config.DATA_DIR / "users.db"

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_VALID_ROLES: Tuple[str, ...] = ("Student", "Data Analyst", "Job Seeker", "Educator", "HR / Recruiter")

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    """Return `(salt_hex, derived_hash_hex)` using scrypt."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return salt.hex(), derived.hex()


def verify_password(password: str, salt_hex: str, expected_hash_hex: str) -> bool:
    """Verify password using constant-time digest comparison."""
    try:
        _, computed_hex = hash_password(password, salt_hex=salt_hex)
        return hmac.compare_digest(computed_hex, expected_hash_hex)
    except Exception:
        return False


def validate_email(email: str) -> bool:
    return bool(_EMAIL_RE.match((email or "").strip()))


def validate_password_strength(password: str) -> Tuple[bool, str]:
    if not password or len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        return False, "Password must include at least one letter and one number."
    return True, ""


class AuthManager:
    """Manages user registration, authentication, and saved profile preferences."""

    def __init__(self, db_path: Path = USERS_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name       TEXT NOT NULL,
                    email           TEXT NOT NULL UNIQUE,
                    role            TEXT NOT NULL DEFAULT 'Student',
                    password_salt   TEXT NOT NULL,
                    password_hash   TEXT NOT NULL,
                    saved_skills    TEXT NOT NULL DEFAULT '[]',
                    target_role     TEXT,
                    experience_lvl  TEXT,
                    created_at      TEXT NOT NULL,
                    last_login_at   TEXT
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_public_user(row: sqlite3.Row) -> Dict[str, object]:
        try:
            saved_skills = json.loads(row["saved_skills"] or "[]")
            if not isinstance(saved_skills, list):
                saved_skills = []
        except Exception:
            saved_skills = []
        return {
            "user_id": int(row["user_id"]),
            "full_name": str(row["full_name"]),
            "email": str(row["email"]),
            "role": str(row["role"]),
            "saved_skills": saved_skills,
            "target_role": row["target_role"],
            "experience_lvl": row["experience_lvl"],
            "created_at": str(row["created_at"]),
            "last_login_at": row["last_login_at"],
            "is_guest": False,
        }

    def register_user(
        self,
        full_name: str,
        email: str,
        password: str,
        confirm_password: str,
        role: str = "Student",
    ) -> Tuple[bool, str, Optional[Dict[str, object]]]:
        """Validate inputs and register a new user account."""
        name = (full_name or "").strip()
        norm_email = (email or "").strip().lower()
        clean_role = role if role in _VALID_ROLES else "Student"

        if len(name) < 2:
            return False, "Please enter your full name (at least 2 characters).", None
        if not validate_email(norm_email):
            return False, "Please enter a valid email address.", None
        ok_pw, pw_msg = validate_password_strength(password)
        if not ok_pw:
            return False, pw_msg, None
        if password != confirm_password:
            return False, "Passwords do not match.", None

        salt_hex, hash_hex = hash_password(password)
        now = _utc_now()
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO users
                        (full_name, email, role, password_salt, password_hash, created_at, last_login_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (name, norm_email, clean_role, salt_hex, hash_hex, now, now),
                )
                user_id = cursor.lastrowid
                row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
                conn.commit()
            return True, "Account created successfully.", self._row_to_public_user(row)
        except sqlite3.IntegrityError:
            return False, "An account with this email already exists. Please sign in.", None
        except Exception as exc:
            logger.exception("User registration error: %s", exc)
            return False, "Could not create account due to a local database error.", None

    def authenticate_user(
        self,
        email: str,
        password: str,
    ) -> Tuple[bool, str, Optional[Dict[str, object]]]:
        """Authenticate an existing user by email and password."""
        norm_email = (email or "").strip().lower()
        if not validate_email(norm_email) or not password:
            return False, "Please enter both a valid email address and password.", None

        try:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM users WHERE email = ?", (norm_email,)).fetchone()
                if row is None or not verify_password(password, row["password_salt"], row["password_hash"]):
                    return False, "Invalid email or password.", None
                now = _utc_now()
                conn.execute("UPDATE users SET last_login_at = ? WHERE user_id = ?", (now, row["user_id"]))
                updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (row["user_id"],)).fetchone()
                conn.commit()
            return True, "Signed in successfully.", self._row_to_public_user(updated)
        except Exception as exc:
            logger.exception("Authentication error: %s", exc)
            return False, "Unable to sign in right now due to a local database error.", None

    def save_user_preferences(
        self,
        user_id: int,
        *,
        skills: List[str],
        target_role: Optional[str] = None,
        experience_lvl: Optional[str] = None,
    ) -> bool:
        """Persist a registered user's skill profile across sessions."""
        try:
            payload = json.dumps(sorted({str(s).strip() for s in skills if str(s).strip()}))
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE users
                    SET saved_skills = ?, target_role = ?, experience_lvl = ?
                    WHERE user_id = ?
                    """,
                    (payload, target_role, experience_lvl, int(user_id)),
                )
                conn.commit()
            return True
        except Exception as exc:
            logger.exception("Failed saving user preferences: %s", exc)
            return False


def make_guest_user() -> Dict[str, object]:
    """Return a clean read-only Guest session profile (no DB record created)."""
    return {
        "user_id": None,
        "full_name": "Guest Explorer",
        "email": "",
        "role": "Guest",
        "saved_skills": [],
        "target_role": None,
        "experience_lvl": None,
        "created_at": _utc_now(),
        "last_login_at": _utc_now(),
        "is_guest": True,
    }


def get_valid_roles() -> Tuple[str, ...]:
    return _VALID_ROLES
