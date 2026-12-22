"""Centralized configuration for TalentFlow AI.

Defines filesystem paths, application metadata, design tokens, dataset registry
entries, and analytical guardrails. Contains no fabricated metrics or secrets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple


# ---------------------------------------------------------------------------
# Project Metadata
# ---------------------------------------------------------------------------
APP_NAME: str = "TalentFlow AI"
APP_TAGLINE: str = "Workforce Skill Demand and Employment Trend Intelligence"
APP_VERSION: str = "1.0.0"
APP_DESCRIPTION: str = (
    "Evidence-based global workforce intelligence platform for analyzing job "
    "postings, skill demand, salary patterns, skill gaps, career pathways, "
    "and employment trends from documented public datasets."
)


# ---------------------------------------------------------------------------
# Filesystem Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
PROVENANCE_MANIFEST_PATH: Path = DATA_DIR / "provenance_manifest.json"

ASSETS_DIR: Path = BASE_DIR / "assets"
STYLES_PATH: Path = ASSETS_DIR / "styles.css"

OUTPUTS_DIR: Path = BASE_DIR / "outputs"
REPORTS_OUTPUT_DIR: Path = OUTPUTS_DIR / "reports"

PAGES_DIR: Path = BASE_DIR / "pages"

# Local SQLite database path (can be overridden via TALENTFLOW_DB_URL)
DATABASE_PATH: Path = Path(
    os.getenv("TALENTFLOW_DB_PATH", str(DATA_DIR / "talentflow.db"))
)
DATABASE_URL: str = os.getenv(
    "TALENTFLOW_DB_URL",
    f"sqlite:///{DATABASE_PATH.as_posix()}",
)


# ---------------------------------------------------------------------------
# Analytical Guardrails
# ---------------------------------------------------------------------------
# Forecasting must not run unless sufficient historical time coverage exists.
MIN_FORECAST_MONTHS: int = 12
MIN_SALARY_SAMPLE_SIZE: int = 30
MIN_SKILL_MENTIONS: int = 5


# ---------------------------------------------------------------------------
# Design System Palette (SaaS Light Theme)
# ---------------------------------------------------------------------------
COLOR_PALETTE: Dict[str, str] = {
    "primary": "#0F172A",       # Slate 900 — headings & primary typography
    "accent": "#2563EB",        # Blue 600 — primary actions & active indicators
    "accent_hover": "#1D4ED8",  # Blue 700 — hover emphasis
    "accent_soft": "#EFF6FF",   # Blue 50 — subtle active backgrounds
    "secondary": "#0D9488",     # Teal 600 — positive / secondary data series
    "warning": "#D97706",       # Amber 600 — caution / pending states
    "danger": "#DC2626",        # Red 600 — errors / deficits
    "background": "#F8FAFC",    # Slate 50 — application canvas
    "surface": "#FFFFFF",       # Pure white — cards & panels
    "border": "#E2E8F0",        # Slate 200 — hairline dividers
    "text_primary": "#0F172A",  # Slate 900
    "text_secondary": "#475569",# Slate 600
    "text_muted": "#64748B",    # Slate 500
}

CHART_SEQUENCE: Tuple[str, ...] = (
    "#2563EB",
    "#0D9488",
    "#475569",
    "#D97706",
    "#6366F1",
    "#64748B",
)


# ---------------------------------------------------------------------------
# Target Dataset Registry (Metadata Placeholders Only)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetSpec:
    """Declarative specification for a supported public dataset."""

    key: str
    name: str
    role: str
    optional: bool
    expected_subdir: str


DATASET_REGISTRY: Tuple[DatasetSpec, ...] = (
    DatasetSpec(
        key="multi_ats_job_postings",
        name="Multi-ATS Global Job Postings",
        role="Primary job-posting demand, locations, dates, and salary text",
        optional=False,
        expected_subdir="multi_ats_job_postings",
    ),
    DatasetSpec(
        key="esco_taxonomy",
        name="ESCO Occupation & Skills Taxonomy",
        role="European multilingual standard for occupation-skill hierarchies",
        optional=False,
        expected_subdir="esco",
    ),
    DatasetSpec(
        key="onet_taxonomy",
        name="O*NET Occupation & Skills Database",
        role="Occupation competency ratings, tasks, and skill frameworks",
        optional=False,
        expected_subdir="onet",
    ),
    DatasetSpec(
        key="headcountlabs_subset",
        name="HeadcountLabs Job-Posting Subset",
        role="Optional supplementary job-posting subset for cross-validation",
        optional=True,
        expected_subdir="headcountlabs",
    ),
)


# ---------------------------------------------------------------------------
# Navigation Metadata (7 Application Modules)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PageSpec:
    """Metadata for a Streamlit multipage module."""

    page_id: str
    title: str
    file_path: str
    icon: str
    section: str
    status: str = "Planned"


MODULE_PAGES: Tuple[PageSpec, ...] = (
    PageSpec(
        page_id="workforce_overview",
        title="Workforce Overview",
        file_path="pages/01_workforce_overview.py",
        icon=":material/dashboard:",
        section="Intelligence",
    ),
    PageSpec(
        page_id="skill_intelligence",
        title="Skill Intelligence",
        file_path="pages/02_skill_intelligence.py",
        icon=":material/psychology:",
        section="Intelligence",
    ),
    PageSpec(
        page_id="employment_trends",
        title="Employment Trend Prediction",
        file_path="pages/03_employment_trends.py",
        icon=":material/trending_up:",
        section="Intelligence",
    ),
    PageSpec(
        page_id="salary_intelligence",
        title="Salary Intelligence",
        file_path="pages/04_salary_intelligence.py",
        icon=":material/payments:",
        section="Intelligence",
    ),
    PageSpec(
        page_id="skill_gap_analyzer",
        title="Skill Gap Analyzer",
        file_path="pages/05_skill_gap_analyzer.py",
        icon=":material/track_changes:",
        section="Guidance",
    ),
    PageSpec(
        page_id="career_recommendations",
        title="Career Recommendations",
        file_path="pages/06_career_recommendations.py",
        icon=":material/explore:",
        section="Guidance",
    ),
    PageSpec(
        page_id="intelligence_reports",
        title="Intelligence Reports",
        file_path="pages/07_intelligence_reports.py",
        icon=":material/description:",
        section="Reporting",
    ),
)


def ensure_directories() -> None:
    """Ensure required local runtime directories exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        ASSETS_DIR,
        OUTPUTS_DIR,
        REPORTS_OUTPUT_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
