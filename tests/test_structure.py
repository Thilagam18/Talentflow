"""Architecture and scaffold smoke tests for TalentFlow AI."""

from __future__ import annotations

import json
import py_compile
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


def test_required_directories_exist() -> None:
    expected_dirs = [
        config.DATA_DIR,
        config.RAW_DATA_DIR,
        config.PROCESSED_DATA_DIR,
        config.ASSETS_DIR,
        config.REPORTS_OUTPUT_DIR,
        config.PAGES_DIR,
        config.BASE_DIR / "src" / "preprocessing",
        config.BASE_DIR / "src" / "analytics",
        config.BASE_DIR / "src" / "models",
        config.BASE_DIR / "src" / "recommendations",
        config.BASE_DIR / "src" / "database",
        config.BASE_DIR / "src" / "reports",
        config.BASE_DIR / "src" / "ui",
        config.BASE_DIR / "tests",
    ]
    for directory in expected_dirs:
        assert directory.is_dir(), f"Missing required directory: {directory}"


def test_seven_module_pages_registered_and_exist() -> None:
    assert len(config.MODULE_PAGES) == 7
    for page in config.MODULE_PAGES:
        page_path = config.BASE_DIR / page.file_path
        assert page_path.is_file(), f"Missing module page: {page_path}"


def test_provenance_manifest_valid_schema() -> None:
    assert config.PROVENANCE_MANIFEST_PATH.is_file()
    manifest = json.loads(config.PROVENANCE_MANIFEST_PATH.read_text(encoding="utf-8"))
    keys = {entry["key"] for entry in manifest["datasets"]}
    expected_keys = {spec.key for spec in config.DATASET_REGISTRY}
    assert keys == expected_keys
    valid_statuses = {
        "not_ingested",
        "ingested",
        "partial_api_sample",
        "complete_csv",
        "missing",
    }
    assert all(entry["status"] in valid_statuses for entry in manifest["datasets"])


def test_python_files_compile_cleanly() -> None:
    py_files = [
        config.BASE_DIR / "app.py",
        config.BASE_DIR / "config.py",
        *config.PAGES_DIR.glob("*.py"),
        *(config.BASE_DIR / "src").rglob("*.py"),
    ]
    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)
