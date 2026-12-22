# Data Directory & Governance

This directory separates **immutable source data** from **processed analytical tables** and tracks source provenance.

## Layout

- `raw/` — Original, unmodified public datasets as downloaded. Git-ignored.
- `processed/` — Cleaned, schema-normalized, and deduplicated outputs created by `src/preprocessing/`. Git-ignored.
- `provenance_manifest.json` — Version-controlled metadata registry tracking exact source, version, download date, license, size, and SHA-256 checksum for every ingested dataset.

## Ingestion Checklist

Before placing any dataset inside `data/raw/<dataset_key>/`:

1. Confirm the **license and terms of use** allow academic/research analysis.
2. Check the **download size and uncompressed disk footprint**.
3. Place raw files inside their designated subdirectory without manual edits:
   - `data/raw/multi_ats_job_postings/`
   - `data/raw/esco/`
   - `data/raw/onet/`
   - `data/raw/headcountlabs/` *(optional)*
4. Update `data/provenance_manifest.json` with source URL, retrieval date, license, file size, and SHA-256 hash.
5. Never commit large raw datasets or personally identifiable information to version control.
