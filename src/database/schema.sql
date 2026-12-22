-- TalentFlow AI — Relational SQLite Schema
-- Preserves source provenance, raw values, and forecasting-eligibility flags.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dataset_sources (
    source_key      TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    optional        INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL,
    license         TEXT,
    version         TEXT,
    source_url      TEXT,
    retrieved_at    TEXT,
    file_size_bytes INTEGER,
    record_count    INTEGER,
    sha256          TEXT,
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id                TEXT PRIMARY KEY,
    source_key            TEXT NOT NULL,
    title_raw             TEXT,
    title                 TEXT,
    normalized_title      TEXT,
    company_name          TEXT,
    ats_name              TEXT,
    industry              TEXT,
    employment_type       TEXT,
    work_model            TEXT,
    experience_level      TEXT,
    education_level       TEXT,
    country_raw           TEXT,
    country_iso2          TEXT,
    country               TEXT,
    city                  TEXT,
    location_resolved     TEXT,
    latitude              REAL,
    longitude             REAL,
    date_posted           TEXT,
    year_month            TEXT,
    snapshot_period       TEXT,
    salary_min_raw        REAL,
    salary_max_raw        REAL,
    salary_currency_raw   TEXT,
    salary_frequency_raw  TEXT,
    skills_required_raw   TEXT,
    job_description       TEXT,
    FOREIGN KEY (source_key) REFERENCES dataset_sources(source_key)
);

CREATE TABLE IF NOT EXISTS skills (
    skill_id          INTEGER PRIMARY KEY,
    skill_key         TEXT NOT NULL UNIQUE,
    skill_name        TEXT NOT NULL,
    skill_category    TEXT,
    taxonomy_source   TEXT,
    in_onet           INTEGER NOT NULL DEFAULT 0,
    is_hot_technology INTEGER NOT NULL DEFAULT 0,
    is_in_demand      INTEGER NOT NULL DEFAULT 0,
    mention_count     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS job_skills (
    job_id      TEXT NOT NULL,
    skill_id    INTEGER NOT NULL,
    source_key  TEXT NOT NULL,
    PRIMARY KEY (job_id, skill_id),
    FOREIGN KEY (job_id) REFERENCES jobs(job_id),
    FOREIGN KEY (skill_id) REFERENCES skills(skill_id)
);

CREATE TABLE IF NOT EXISTS occupations (
    occupation_code TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    description     TEXT,
    job_zone        INTEGER,
    source_key      TEXT NOT NULL,
    FOREIGN KEY (source_key) REFERENCES dataset_sources(source_key)
);

CREATE TABLE IF NOT EXISTS occupation_skills (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    occupation_code   TEXT NOT NULL,
    element_id        TEXT,
    skill_name_raw    TEXT NOT NULL,
    canonical_name    TEXT NOT NULL,
    skill_key         TEXT NOT NULL,
    skill_category    TEXT NOT NULL,
    relation_type     TEXT NOT NULL,
    importance_score  REAL,
    level_score       REAL,
    hot_technology    INTEGER NOT NULL DEFAULT 0,
    in_demand         INTEGER NOT NULL DEFAULT 0,
    source_key        TEXT NOT NULL,
    FOREIGN KEY (occupation_code) REFERENCES occupations(occupation_code)
);

CREATE TABLE IF NOT EXISTS salary_records (
    salary_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id                TEXT NOT NULL,
    source_key            TEXT NOT NULL,
    salary_min_raw        REAL,
    salary_max_raw        REAL,
    currency              TEXT,
    frequency_raw         TEXT,
    frequency_std         TEXT,
    annualized_min        REAL,
    annualized_max        REAL,
    annualization_assumed INTEGER NOT NULL DEFAULT 0,
    is_valid_range        INTEGER NOT NULL DEFAULT 0,
    validation_flag       TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id)
);

CREATE TABLE IF NOT EXISTS monthly_demand (
    source_key                TEXT NOT NULL,
    year_month                TEXT NOT NULL,
    posting_count             INTEGER NOT NULL,
    share_of_source_dated_pct REAL NOT NULL,
    is_snapshot_period        INTEGER NOT NULL DEFAULT 0,
    forecast_eligible         INTEGER NOT NULL DEFAULT 0,
    ineligibility_reason      TEXT,
    PRIMARY KEY (source_key, year_month),
    FOREIGN KEY (source_key) REFERENCES dataset_sources(source_key)
);

-- Indexes for analytical dashboard queries
CREATE INDEX IF NOT EXISTS idx_jobs_source ON jobs(source_key);
CREATE INDEX IF NOT EXISTS idx_jobs_country ON jobs(country_iso2, country);
CREATE INDEX IF NOT EXISTS idx_jobs_title ON jobs(normalized_title);
CREATE INDEX IF NOT EXISTS idx_jobs_year_month ON jobs(year_month);
CREATE INDEX IF NOT EXISTS idx_jobs_work_model ON jobs(work_model);

CREATE INDEX IF NOT EXISTS idx_skills_name ON skills(skill_name);
CREATE INDEX IF NOT EXISTS idx_skills_mentions ON skills(mention_count DESC);

CREATE INDEX IF NOT EXISTS idx_job_skills_skill ON job_skills(skill_id);

CREATE INDEX IF NOT EXISTS idx_occ_skills_occ ON occupation_skills(occupation_code);
CREATE INDEX IF NOT EXISTS idx_occ_skills_key ON occupation_skills(skill_key);

CREATE INDEX IF NOT EXISTS idx_salary_valid ON salary_records(is_valid_range, currency);
CREATE INDEX IF NOT EXISTS idx_salary_job ON salary_records(job_id);
