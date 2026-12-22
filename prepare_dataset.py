"""Reproducible end-to-end dataset preparation pipeline for TalentFlow AI.

Usage (Windows PowerShell):
    .venv\\Scripts\\python.exe prepare_dataset.py

Pipeline stages:
1. Load verified raw datasets from `data/raw/` (read-only).
2. Inspect raw schemas, missingness, and ESCO availability.
3. Clean, standardize, and conservatively deduplicate job postings.
4. Normalize skills and integrate O*NET 31.1 occupations & competencies.
5. Validate salaries while preserving original currency and pay frequency.
6. Compute `monthly_demand` with explicit forecasting-eligibility flags.
7. Write processed Parquet outputs to `data/processed/` and load SQLite.
8. Update `data/provenance_manifest.json` and generate `reports/data_quality_report.md`.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd

import config
from src.database.database_manager import DatabaseManager
from src.preprocessing.data_cleaner import (
    build_monthly_demand,
    clean_headcountlabs_jobs,
    clean_nextgig_jobs,
)
from src.preprocessing.data_loader import (
    compute_sha256,
    inspect_dataframe,
    inspect_esco_status,
    load_headcountlabs_jobs,
    load_nextgig_jobs,
    load_onet_tables,
)
from src.preprocessing.data_validator import (
    compute_quality_summary,
    write_data_quality_report,
)
from src.preprocessing.salary_processor import build_salary_records
from src.preprocessing.skill_normalizer import (
    build_onet_occupation_and_skill_tables,
    build_unified_skills_and_job_links,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("prepare_dataset")

REPORT_PATH: Path = config.BASE_DIR / "reports" / "data_quality_report.md"


def _build_provenance_entries(
    *,
    raw_dir: Path,
    clean_stats: Dict[str, Dict[str, int]],
    onet_occ_count: int,
    esco_status: Dict[str, object],
) -> List[Dict[str, object]]:
    now_iso = datetime.now(timezone.utc).isoformat()
    entries: List[Dict[str, object]] = []

    # 1. NextGig-Rocks
    ng_file = raw_dir / "multi_ats_job_postings" / "nextgig_jobs_2026-06.parquet"
    entries.append(
        {
            "key": "multi_ats_job_postings",
            "name": "Multi-ATS Global Job Postings Snapshot (June 2026)",
            "optional": 0,
            "status": "ingested" if ng_file.exists() else "missing",
            "license": "CC BY 4.0",
            "version": "2026-06",
            "source_url": "https://huggingface.co/datasets/NextGig-Rocks/global-job-postings-multi-ats",
            "retrieved_at": now_iso if ng_file.exists() else None,
            "file_size_bytes": ng_file.stat().st_size if ng_file.exists() else None,
            "record_count": clean_stats.get("multi_ats_job_postings", {}).get("raw_rows"),
            "sha256": compute_sha256(ng_file) if ng_file.exists() else None,
            "notes": "Attribution: NextGig (https://www.nextgig.rocks). Point-in-time snapshot; sparse date_posted.",
        }
    )

    # 2. ESCO
    entries.append(
        {
            "key": "esco_taxonomy",
            "name": "ESCO Occupation & Skills Taxonomy",
            "optional": 0,
            "status": str(esco_status.get("status", "not_available")),
            "license": "CC BY 4.0 / Decision 2011/833/EU",
            "version": "API v1.2.x check",
            "source_url": "https://esco.ec.europa.eu/en/use-esco/download",
            "retrieved_at": now_iso if esco_status.get("partial_api_files") else None,
            "file_size_bytes": None,
            "record_count": None,
            "sha256": None,
            "notes": str(esco_status.get("details")),
        }
    )

    # 3. O*NET 31.1
    onet_zip = raw_dir / "onet" / "db_31_1_csv.zip"
    entries.append(
        {
            "key": "onet_taxonomy",
            "name": "O*NET 31.1 Database (December 2026 Release)",
            "optional": 0,
            "status": "ingested" if onet_occ_count > 0 else "missing",
            "license": "CC BY 4.0",
            "version": "31.1",
            "source_url": "https://www.onetcenter.org/dl_files/database/db_31_1_csv.zip",
            "retrieved_at": now_iso if onet_zip.exists() else None,
            "file_size_bytes": onet_zip.stat().st_size if onet_zip.exists() else None,
            "record_count": onet_occ_count if onet_occ_count > 0 else None,
            "sha256": compute_sha256(onet_zip) if onet_zip.exists() else None,
            "notes": "Attribution: O*NET Database, U.S. Department of Labor/ETA.",
        }
    )

    # 4. HeadcountLabs Tech Jobs
    hcl_file = raw_dir / "headcountlabs" / "tech_jobs_part_0.parquet"
    entries.append(
        {
            "key": "headcountlabs_subset",
            "name": "HeadcountLabs Tech & Software Jobs Snapshot (2026-10-19)",
            "optional": 1,
            "status": "ingested" if hcl_file.exists() else "missing",
            "license": "ODbL 1.0 (DbCL 1.0 for database contents)",
            "version": "2026-10-19",
            "source_url": "https://huggingface.co/datasets/HeadcountLabs/tech-jobs",
            "retrieved_at": now_iso if hcl_file.exists() else None,
            "file_size_bytes": hcl_file.stat().st_size if hcl_file.exists() else None,
            "record_count": clean_stats.get("headcountlabs_subset", {}).get("raw_rows"),
            "sha256": compute_sha256(hcl_file) if hcl_file.exists() else None,
            "notes": "Supplementary active-job snapshot; no description/skills text in public parquet.",
        }
    )
    return entries


def main() -> int:
    config.ensure_directories()
    logger.info("Starting TalentFlow AI dataset preparation pipeline")

    raw_inspections: Dict[str, Dict[str, object]] = {}
    clean_stats: Dict[str, Dict[str, int]] = {}
    job_frames: List[pd.DataFrame] = []

    # Stage 1–3: Job postings
    ng_raw = load_nextgig_jobs()
    if ng_raw is None:
        logger.error("Primary NextGig-Rocks dataset missing. Aborting pipeline.")
        return 1
    raw_inspections["multi_ats_job_postings"] = inspect_dataframe(ng_raw, "multi_ats_job_postings")
    ng_clean, ng_stat = clean_nextgig_jobs(ng_raw)
    clean_stats["multi_ats_job_postings"] = ng_stat
    job_frames.append(ng_clean)

    hcl_raw = load_headcountlabs_jobs()
    if hcl_raw is not None:
        raw_inspections["headcountlabs_subset"] = inspect_dataframe(hcl_raw, "headcountlabs_subset")
        hcl_clean, hcl_stat = clean_headcountlabs_jobs(hcl_raw)
        clean_stats["headcountlabs_subset"] = hcl_stat
        job_frames.append(hcl_clean)

    jobs_df = pd.concat(job_frames, ignore_index=True)
    logger.info("Combined jobs table: %d rows", len(jobs_df))

    # Stage 4: O*NET taxonomy & ESCO status check
    onet_tables = load_onet_tables()
    if not onet_tables:
        logger.error("O*NET 31.1 tables missing. Aborting pipeline.")
        return 1
    for tname, tdf in onet_tables.items():
        if tname in {"occupation_data", "occupations", "essential_skills", "software_skills"}:
            raw_inspections[f"onet_{tname}"] = inspect_dataframe(tdf, f"onet_{tname}")

    esco_status = inspect_esco_status()
    logger.info("ESCO status: %s", esco_status["status"])

    occupations_df, onet_skills_df, occ_skills_df = build_onet_occupation_and_skill_tables(onet_tables)
    skills_df, job_skills_df = build_unified_skills_and_job_links(jobs_df, onet_skills_df)

    # Stage 5: Salaries
    salary_df = build_salary_records(jobs_df)

    # Stage 6: Monthly demand & forecasting feasibility
    monthly_df = build_monthly_demand(jobs_df)

    # Provenance manifest
    provenance_entries = _build_provenance_entries(
        raw_dir=config.RAW_DATA_DIR,
        clean_stats=clean_stats,
        onet_occ_count=len(occupations_df),
        esco_status=esco_status,
    )
    manifest_payload = {
        "schema_version": "1.0",
        "project": config.APP_NAME,
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "notes": "Updated automatically by prepare_dataset.py using verified raw files and SHA-256 checksums.",
        "datasets": provenance_entries,
    }
    config.PROVENANCE_MANIFEST_PATH.write_text(
        json.dumps(manifest_payload, indent=2), encoding="utf-8"
    )
    logger.info("Updated provenance manifest: %s", config.PROVENANCE_MANIFEST_PATH)

    # Stage 7: Save processed Parquet files
    proc = config.PROCESSED_DATA_DIR
    tables_to_save = {
        "jobs": jobs_df,
        "skills": skills_df,
        "job_skills": job_skills_df,
        "occupations": occupations_df,
        "occupation_skills": occ_skills_df,
        "salary_records": salary_df,
        "monthly_demand": monthly_df,
    }
    for name, df in tables_to_save.items():
        out_path = proc / f"{name}.parquet"
        df.to_parquet(out_path, index=False)
        logger.info("Saved processed Parquet: %s (%d rows)", out_path.name, len(df))

    # Load SQLite database cleanly
    db = DatabaseManager(config.DATABASE_PATH)
    db.initialize_schema(reset=True)
    sources_df = pd.DataFrame(provenance_entries).rename(columns={"key": "source_key"})
    db.load_dataframe("dataset_sources", sources_df)
    for name, df in tables_to_save.items():
        db.load_dataframe(name, df)

    db_counts = db.get_table_counts()
    logger.info("Verified SQLite table counts: %s", db_counts)

    # Stage 8: Validation report
    summary = compute_quality_summary(
        raw_inspections=raw_inspections,
        clean_stats=clean_stats,
        jobs_df=jobs_df,
        skills_df=skills_df,
        job_skills_df=job_skills_df,
        occupations_df=occupations_df,
        occ_skills_df=occ_skills_df,
        salary_df=salary_df,
        monthly_df=monthly_df,
        esco_status=esco_status,
        provenance_entries=provenance_entries,
    )
    write_data_quality_report(summary, REPORT_PATH)
    summary_json_path = proc / "validation_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info("Pipeline completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
