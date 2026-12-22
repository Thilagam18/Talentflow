# TalentFlow AI — Workforce Skill Demand and Employment Trend Intelligence

**Version:** `1.1.0` · **Type:** B.Tech Artificial Intelligence & Data Science Mini Project · **Platform:** Python + Streamlit + SQLite + Scikit-learn + ReportLab

An evidence-based global workforce intelligence platform with **secure `scrypt` authentication (Sign In / Create Account / Guest Mode)**, polished SaaS light-theme UI/UX, verified public job-posting and occupation-taxonomy datasets, leakage-free ML evaluation, explainable career recommendations, and downloadable PDF briefings.

---

## Real-World Problem Statement

Students, job seekers, educators, and HR analysts face fragmented labor-market data spread across incompatible Applicant Tracking Systems (ATS), inconsistent job titles, mixed currencies/pay units, and unverified hype-driven career advice. Many portfolio dashboards fabricate dummy records or run forecasting models on single snapshots, producing misleading conclusions.

**TalentFlow AI** solves this by enforcing strict data provenance, currency/unit normalization, leakage-free ML evaluation, and honest statistical feasibility gating.

---

## Objectives

1. Ingest and normalize real, license-verified public job postings and occupation taxonomies into a clean relational SQLite database.
2. Deliver interactive global workforce, skill-demand, co-occurrence, and single-currency salary intelligence.
3. Evaluate employment-trend forecasting **only** when historical coverage is statistically valid (disabling misleading snapshot forecasts).
4. Train and validate salary regression and unsupervised job-role clustering models using strict leakage prevention.
5. Provide explainable, dataset-grounded skill-gap diagnostics, Top-5 career recommendations, and prioritized learning roadmaps.
6. Generate downloadable, branded A4 PDF briefings via ReportLab with embedded provenance and caveats.

---

## Key Features (7 Interactive Modules)

| # | Module | Highlights |
| --- | --- | --- |
| 1 | **Workforce Overview** | Dynamic KPIs (`406,294` postings), ISO-3 global choropleth map, top roles/companies/countries, work-model split, employment types, coverage-checked industry view, and multi-attribute filters. |
| 2 | **Skill Intelligence** | Top demanded skills (`76,322` annotated postings denominator), Technical vs. Non-Technical split, Role × Skill & Country × Skill heatmaps, sparse-matrix co-occurrence pairs, O\*NET 31.1 Hot Tech tools, and emerging-skill feasibility check. |
| 3 | **Employment Trend Prediction** | Observed posting-volume diagnostics, country/role comparisons, strict feasibility gating warning (no fake forecasts), and **live TF-IDF + K-Means role clustering** (`k = 12`, Silhouette `0.1522`). |
| 4 | **Salary Intelligence** | Strictly single-currency annualized cohorts (no assumed FX), outlier & validation audits, P25–Median–P75 range charts, and a **live USD Salary Estimator** (`Gradient Boosting Regressor`, `R² = 0.5022`). |
| 5 | **Skill Gap Analyzer** | Recognized-skill multiselect + manual entry, job-posting or O\*NET 31.1 benchmark switch, coverage gauge, matched vs. missing stacked chart, and multi-role comparison. |
| 6 | **Career Recommendations** | Explainable content-based Top-`N` matches (`0–100` compatibility score, **not** hiring probability), plain-English rationales, and prioritized High/Medium/Additional learning roadmap. |
| 7 | **Intelligence Reports** | On-demand downloadable ReportLab PDFs: Global Workforce, Country-Specific, Skill Demand, Salary Intelligence, and Personal Skill-Gap briefings. |

---

## Technology Stack

- **Frontend / Web App:** Streamlit `1.69+` (`st.navigation` multipage SaaS UI)
- **Data Engineering:** Pandas, NumPy, PyArrow (Parquet), SciPy (sparse co-occurrence)
- **Visualizations:** Plotly `6.9+` (interactive charts + ISO-3 choropleth)
- **Machine Learning:** Scikit-learn `1.9+`, Joblib (pipelines, `GroupShuffleSplit`, TF-IDF, SVD, K-Means, PCA, Regression)
- **Database:** SQLite (`WAL` mode, indexed relational schema) + SQLAlchemy
- **PDF Reporting:** ReportLab `4.5+` (native vector bar charts — zero headless browser dependency)
- **Testing:** pytest `8.4+` + Streamlit `AppTest`

*(Note: `spaCy` is optional in `requirements.txt` and not required at runtime because skills are pre-extracted and normalized during pipeline preparation.)*

---

## System Architecture

```mermaid
flowchart LR
    A["Public Raw Datasets\n(NextGig-Rocks, O*NET 31.1,\nHeadcountLabs)"] --> B["Preprocessing Pipeline\n(prepare_dataset.py)"]
    B --> C["Processed Parquet\n+ SQLite (talentflow.db)"]
    C --> D["Analytics & Plotly Layer\n(src/analytics/)"]
    C --> E["ML Pipelines & Artifacts\n(src/models/ + saved_models/)"]
    C --> F["Recommendation Engine\n(src/recommendations/)"]
    D --> G["Streamlit SaaS App\n(app.py + 7 pages)"]
    E --> G
    F --> G
    G --> H["ReportLab PDF Export\n(src/reports/)"]
```

---

## Dataset Sources & Licenses

| Source Key | Dataset | Records (Raw → Clean) | License | Origin |
| --- | --- | --- | --- | --- |
| `multi_ats_job_postings` | Multi-ATS Global Job Postings Snapshot (`2026-06`) | `112,816` → `106,014` | CC BY 4.0 | [NextGig-Rocks on Hugging Face](https://huggingface.co/datasets/NextGig-Rocks/global-job-postings-multi-ats) |
| `onet_taxonomy` | O\*NET 31.1 Database (`December 2026`) | `1,016` occupations · `93,701` links | CC BY 4.0 | [O\*NET Resource Center](https://www.onetcenter.org/dl_files/database/db_31_1_csv.zip) |
| `headcountlabs_subset` | HeadcountLabs Tech Jobs (`2026-10-19`) | `300,280` → `300,280` | ODbL 1.0 / DbCL 1.0 | [HeadcountLabs on Hugging Face](https://huggingface.co/datasets/HeadcountLabs/tech-jobs) |
| `esco_taxonomy` | ESCO Classification (English) | *Manual CSV download required* | CC BY 4.0 / Decision 2011/833/EU | [Official ESCO Portal](https://esco.ec.europa.eu/en/use-esco/download) |

Attribution is preserved inside `data/provenance_manifest.json`, the SQLite `dataset_sources` table, and every generated PDF report.

---

## Windows 11 Installation & Execution

```powershell
# 1. Open the project folder
cd C:\Users\THILAGAM\.gemini\antigravity\scratch\talentflow-ai

# 2. Create and activate the virtual environment (if not already present)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Run dataset preparation (when raw datasets are placed in data/raw/)
python prepare_dataset.py

# 5. Train & evaluate ML models (generates saved_models/*.joblib)
python scripts\run_models.py

# 6. Run automated test suite
pytest -v tests

# 7. Launch the Streamlit web application
streamlit run app.py
```

---

## Application Screenshots

> *No fabricated screenshots are bundled.* Capture live screenshots after running `streamlit run app.py` and save them under `assets/screenshots/` (e.g., `01_workforce_overview.png` through `07_intelligence_reports.png`) to embed them here for your college submission.

---

## Verified Model Summary

- **USD Salary Prediction (`GroupShuffleSplit` by `company_name`, `33,721` train / `9,121` test):**
  - Best model: **Gradient Boosting Regressor** — **`R² = 0.5022`**, **`RMSE = $37,624.62`** (`-33.2%` vs. Median Baseline), `MAE = $19,780.83`.
- **Job-Role Clustering (`40,000` skill-annotated postings, TF-IDF + SVD + MiniBatchKMeans):**
  - Optimal **`k = 12`** — **Silhouette `0.1522`**, Davies-Bouldin `2.2355`.
- **Demand Forecasting:** **Strictly gated (`blocked_insufficient_history`)** due to snapshot / survivorship bias.

---

## Known Limitations

1. Snapshot datasets cannot establish unbiased longitudinal hiring trends or emerging-skill growth rates.
2. `industry` is `98.26%` missing (`1.74%` covered) across combined postings.
3. HeadcountLabs public Parquet excludes job descriptions and extracted skills.
4. No live/historical FX rates are assumed; salaries are analyzed strictly within original currencies.
5. Full ESCO v1.2 bulk CSV requires interactive email registration on the European Commission portal.
6. Salary model scope applies strictly to USD cross-industry postings from `multi_ats_job_postings`.

---

## Future Enhancements

- Automate monthly scheduled ingestion of snapshots to unlock genuine longitudinal trend forecasting.
- Integrate full ESCO v1.2 CSV hierarchy for European occupation-skill crosswalks.
- Add dated, source-cited FX conversion tables for optional cross-currency comparisons.
- Expand optional raw-text skill extraction using `spaCy` (`en_core_web_sm`).
- Add distinct-company minimum thresholds inside salary rankings to reduce single-employer batch effects.

---

## Online Deployment (Streamlit Community Cloud — Free)

The codebase uses relative paths only, includes `.streamlit/config.toml`, and supports **automatic Parquet fallback + optional HTTPS bootstrap** so you never need to commit the `346 MB` SQLite database (`data/talentflow.db`) to GitHub.

1. Push this repository (code, configs, docs, `reports/`, `data/provenance_manifest.json`) to GitHub.
2. Create a **free GitHub Release** (e.g., tag `v1.0.0`) and attach the 7 processed Parquet files (`70.65 MB` total) and 2 saved models (`1.76 MB` total):
   - `data/processed/*.parquet`
   - `saved_models/*.joblib`
3. Open [share.streamlit.io](https://share.streamlit.io), select your GitHub repo, branch `main`, **Main file path:** `app.py`, **Python version:** `3.11`.
4. Under **Advanced Settings → Secrets**, add:
   ```toml
   TALENTFLOW_DATA_BASE_URL = "https://github.com/Thilagam18/Talentflow/releases/download/v1.0.0"
   ```
5. Click **Deploy**. On first startup, TalentFlow AI downloads the verified processed assets over HTTPS and caches them in memory via `@st.cache_data` / `@st.cache_resource`.

See `.streamlit/secrets.toml.example` for reference.

---

## Documentation Index

- [Project Report](docs/PROJECT_REPORT.md)
- [Testing & QA Report](docs/TESTING_REPORT.md)
- [Presentation Outline](docs/PROJECT_PRESENTATION.md)
- [Data Quality Report](reports/data_quality_report.md)
