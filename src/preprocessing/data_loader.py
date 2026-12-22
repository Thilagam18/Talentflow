"""Dataset loading and provenance inspection utilities for TalentFlow AI.

Reads raw public datasets from `data/raw/` without mutating source files.
Supports:
- Multi-ATS Global Job Postings Snapshot (June 2026) — Parquet
- O*NET 31.1 Database — CSV archive
- HeadcountLabs Tech Jobs Snapshot (optional) — Parquet
- ESCO v1.2 CSV exports (loaded automatically if placed in `data/raw/esco/`)
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

import config

logger = logging.getLogger(__name__)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_nextgig_jobs(raw_dir: Path = config.RAW_DATA_DIR) -> Optional[pd.DataFrame]:
    """Load the primary Multi-ATS Global Job Postings Parquet snapshot."""
    target = raw_dir / "multi_ats_job_postings" / "nextgig_jobs_2026-06.parquet"
    if not target.exists():
        logger.warning("Primary dataset not found: %s", target)
        return None
    logger.info("Loading NextGig-Rocks snapshot from %s", target)
    df = pd.read_parquet(target)
    logger.info("Loaded NextGig-Rocks: %d rows, %d columns", len(df), df.shape[1])
    return df


def load_headcountlabs_jobs(raw_dir: Path = config.RAW_DATA_DIR) -> Optional[pd.DataFrame]:
    """Load the optional HeadcountLabs Tech Jobs Parquet snapshot."""
    target = raw_dir / "headcountlabs" / "tech_jobs_part_0.parquet"
    if not target.exists():
        logger.info("Optional HeadcountLabs dataset not present: %s", target)
        return None
    logger.info("Loading HeadcountLabs tech-jobs snapshot from %s", target)
    df = pd.read_parquet(target)
    logger.info("Loaded HeadcountLabs tech-jobs: %d rows, %d columns", len(df), df.shape[1])
    return df


def _resolve_onet_csv_dir(raw_dir: Path) -> Optional[Path]:
    """Locate the extracted O*NET CSV directory inside `data/raw/onet/`."""
    onet_root = raw_dir / "onet"
    if not onet_root.exists():
        return None
    direct = onet_root / "db_31_1_csv"
    if direct.is_dir() and (direct / "occupation_data.csv").exists():
        return direct
    for child in onet_root.iterdir():
        if child.is_dir() and (child / "occupation_data.csv").exists():
            return child
    if (onet_root / "occupation_data.csv").exists():
        return onet_root
    return None


def load_onet_tables(raw_dir: Path = config.RAW_DATA_DIR) -> Dict[str, pd.DataFrame]:
    """Load core O*NET 31.1 CSV tables required for occupations and skills."""
    onet_dir = _resolve_onet_csv_dir(raw_dir)
    if onet_dir is None:
        logger.warning("O*NET CSV directory not found under %s", raw_dir / "onet")
        return {}

    required_files = {
        "occupations": "occupation_data.csv",
        "job_zones": "job_zones.csv",
        "essential_skills": "essential_skills.csv",
        "transferable_skills": "transferable_skills.csv",
        "knowledge": "knowledge.csv",
        "software_skills": "software_skills.csv",
        "related_occupations": "related_occupations.csv",
    }

    tables: Dict[str, pd.DataFrame] = {}
    for key, filename in required_files.items():
        path = onet_dir / filename
        if not path.exists():
            logger.warning("O*NET file missing: %s", path)
            continue
        df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        tables[key] = df
        logger.info("Loaded O*NET %s: %d rows, %d columns", key, len(df), df.shape[1])
    return tables


def inspect_esco_status(raw_dir: Path = config.RAW_DATA_DIR) -> Dict[str, object]:
    """Inspect whether complete ESCO CSV files or only partial API JSONs exist."""
    esco_dir = raw_dir / "esco"
    result: Dict[str, object] = {
        "status": "not_available",
        "csv_files_present": False,
        "partial_api_files": [],
        "details": "ESCO directory not found.",
    }
    if not esco_dir.exists():
        return result

    csv_names = [
        "occupations_en.csv",
        "skills_en.csv",
        "occupationSkillRelations_en.csv",
    ]
    if all((esco_dir / name).exists() for name in csv_names):
        result["status"] = "complete_csv"
        result["csv_files_present"] = True
        result["details"] = "Official ESCO English CSV package detected."
        return result

    partial_info = []
    for json_file in sorted(esco_dir.glob("*.json")):
        try:
            payload = json.loads(json_file.read_text(encoding="utf-8"))
            partial_info.append(
                {
                    "file": json_file.name,
                    "entity_type": payload.get("entity_type"),
                    "reported_total": payload.get("reported_total"),
                    "retrieved_count": payload.get("retrieved_count"),
                }
            )
        except Exception as exc:
            logger.warning("Unable to parse %s: %s", json_file, exc)

    if partial_info:
        result["status"] = "partial_api_sample"
        result["partial_api_files"] = partial_info
        result["details"] = (
            "Only partial ESCO REST API JSON samples are present; excluded from "
            "integrated SQLite tables to avoid taxonomy bias. Download the full "
            "English CSV package from https://esco.ec.europa.eu/en/use-esco/download "
            "and place the CSVs in data/raw/esco/ to integrate full ESCO."
        )
    return result


def load_esco_csv_tables(raw_dir: Path = config.RAW_DATA_DIR) -> Dict[str, pd.DataFrame]:
    """Load complete official ESCO English CSV files when manually placed in `data/raw/esco/`."""
    esco_dir = raw_dir / "esco"
    mapping = {
        "occupations": "occupations_en.csv",
        "skills": "skills_en.csv",
        "occupation_skill_relations": "occupationSkillRelations_en.csv",
    }
    if not all((esco_dir / fname).exists() for fname in mapping.values()):
        return {}
    tables: Dict[str, pd.DataFrame] = {}
    for key, fname in mapping.items():
        path = esco_dir / fname
        tables[key] = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        logger.info("Loaded ESCO %s: %d rows", key, len(tables[key]))
    return tables


def inspect_dataframe(df: pd.DataFrame, name: str) -> Dict[str, object]:
    """Produce a factual schema and quality summary dictionary for a DataFrame."""
    missing_pct = (df.isna().mean() * 100).round(2).to_dict()
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return {
        "name": name,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": dtypes,
        "missing_pct": missing_pct,
        "exact_duplicate_rows": int(df.duplicated().sum()) if df.shape[1] <= 50 else 0,
    }
