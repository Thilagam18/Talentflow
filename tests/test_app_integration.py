"""Integration tests for ReportLab PDF generation, filters, and app compilation."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.reports import generate_pdf_report  # noqa: E402
from src.ui.data_service import apply_job_filters  # noqa: E402


def test_pdf_generator_produces_valid_pdf_bytes() -> None:
    sample_df = pd.DataFrame(
        {"country": ["United States", "India"], "posting_count": [205742, 38260]}
    )
    pdf_bytes, saved_path = generate_pdf_report(
        report_title="Smoke Test Workforce Briefing",
        subtitle="Verifying ReportLab layout, vector bar chart, and tables.",
        filters={"Scope": "Test"},
        kpis=(("Total", "244,002"), ("Countries", "2")),
        sections=[
            {
                "heading": "Top Countries",
                "summary": "Verified test table and vector chart.",
                "chart": {
                    "title": "Postings",
                    "labels": ["United States", "India"],
                    "values": [205742, 38260],
                    "color": "blue",
                },
                "table": sample_df,
            }
        ],
        limitations=["Test limitation entry."],
        save_filename=None,
    )
    assert saved_path is None
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500


def test_apply_job_filters_handles_filters_and_empty() -> None:
    empty_res = apply_job_filters(pd.DataFrame(), countries=["India"])
    assert empty_res.empty

    df = pd.DataFrame(
        {
            "source_key": ["a", "a", "b"],
            "country": ["India", "United States", "India"],
            "normalized_title": ["data engineer", "software engineer", "data analyst"],
            "employment_type": ["Full-time", "Contract", "Full-time"],
            "work_model": ["Hybrid", "Remote", "On-site"],
            "experience_level": ["Mid", "Senior", "Entry"],
            "year_month": ["2026-06", "2026-09", "2026-06"],
        }
    )
    res = apply_job_filters(
        df,
        source_key="a",
        countries=["India"],
        role_query="data",
        employment_types=["Full-time"],
        work_models=["Hybrid"],
        experience_levels=["Mid"],
        year_month_range=("2026-01", "2026-06"),
    )
    assert len(res) == 1
    assert res.iloc[0]["normalized_title"] == "data engineer"


def test_all_streamlit_pages_and_ui_compile() -> None:
    files = [
        config.BASE_DIR / "app.py",
        config.BASE_DIR / "config.py",
        *(config.BASE_DIR / "pages").glob("*.py"),
        *(config.BASE_DIR / "src" / "ui").glob("*.py"),
        *(config.BASE_DIR / "src" / "reports").glob("*.py"),
    ]
    for path in files:
        py_compile.compile(str(path), doraise=True)


def test_cloud_parquet_fallback_and_non_https_guard(monkeypatch) -> None:
    from src.ui import data_service

    # Simulate cloud environment where SQLite DB is absent
    monkeypatch.setattr(data_service, "db_available", lambda: False)
    assert data_service.get_storage_mode() in {"Parquet (cloud)", "External HTTPS URL", "Data missing"}

    df = data_service._load_table("monthly_demand")
    assert not df.empty and "year_month" in df.columns

    sources = data_service.load_dataset_sources.__wrapped__()
    assert not sources.empty and "name" in sources.columns

    # Non-HTTPS URLs must be rejected
    monkeypatch.setenv("TALENTFLOW_DATA_BASE_URL", "http://insecure.example.com/data")
    assert data_service._get_data_base_url() is None
