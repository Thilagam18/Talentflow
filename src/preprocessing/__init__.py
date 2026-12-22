"""Data ingestion, validation, cleaning, normalization, and NLP extraction.

Planned responsibilities (to be implemented after dataset inspection):
- Load verified raw files from `data/raw/` without mutating originals.
- Validate schemas, data types, missingness, duplicates, and date coverage.
- Normalize locations, titles, currencies, and timestamps.
- Extract and map skills against ESCO and O*NET taxonomies using spaCy.
- Persist clean analytical tables to `data/processed/` and SQLite.
"""
