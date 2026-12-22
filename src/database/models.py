"""SQLAlchemy declarative base for TalentFlow AI tables.

Concrete ORM tables (job postings, skills, occupations, dataset provenance,
and generated report logs) will be defined once raw dataset schemas are verified.
"""

from __future__ import annotations

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Shared declarative base class for all ORM entities."""
