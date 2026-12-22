# TalentFlow AI — Academic Project Report

**Title:** TalentFlow AI – Workforce Skill Demand and Employment Trend Intelligence  
**Program:** B.Tech in Artificial Intelligence and Data Science (Mini Project)  
**Version:** `1.0.0`

---

## 1. Abstract

TalentFlow AI is an end-to-end, evidence-based workforce intelligence platform built to analyze real global job-posting and occupation-taxonomy datasets, quantify in-demand technical and soft skills, evaluate compensation patterns safely within single currencies, cluster similar job roles, identify individual skill gaps, recommend aligned career pathways, and generate downloadable PDF briefings. Unlike demonstration dashboards reliant on synthetic records, TalentFlow AI integrates **`406,294` cleaned public job postings**, **`61,265` unified skills**, **`1,016` O\*NET 31.1 occupations**, and **`122,269` validated annualized salary records** into an indexed SQLite warehouse. Strict methodological guardrails prevent data leakage (`GroupShuffleSplit` by employer), avoid cross-currency distortion, and explicitly block misleading time-series forecasts when longitudinal history is absent.

---

## 2. Introduction

Rapid evolution in software, cloud, data, AI, healthcare, and service sectors makes accurate labor-market intelligence essential for students, educators, and employers. Public job-posting snapshots contain rich empirical signals about role titles, required skills, remote/hybrid work models, and salary transparency — yet extracting trustworthy insights requires disciplined data engineering, normalization, statistical validation, and transparent machine learning.

---

## 3. Problem Statement

Existing entry-level career tools and student dashboards frequently suffer from:
1. Fabricated or unverified dummy data masquerading as labor-market evidence.
2. Unnormalized countries, duplicate postings, mixed currencies, and hourly-vs-annual pay confusion.
3. Invalid time-series forecasts fitted on single point-in-time snapshots suffering active-listing survivorship bias.
4. Opaque "hiring probability" claims from heuristic matching systems.

---

## 4. Existing System vs. Proposed System

| Aspect | Typical Existing Dashboards | TalentFlow AI (Proposed) |
| --- | --- | --- |
| Data Integrity | Often static CSVs or synthetic rows | Verified public datasets with SHA-256 provenance & licenses |
| Salary Handling | Pools currencies/units blindly | Strictly single-currency, annualized, outlier-screened with audit flags |
| Forecasting | Generates misleading curves from snapshots | Empirical feasibility gate blocks invalid forecasts |
| ML Validation | Random splits causing employer/target leakage | `GroupShuffleSplit` by `company_name`; pipelines fit on train only |
| Career Advice | Black-box percentages / fake course links | Explainable overlap + TF-IDF similarity; zero fabricated URLs |
| Reporting | Screenshots or manual copy-paste | On-demand ReportLab A4 vector PDFs with caveats |

---

## 5. Objectives

1. Construct a modular, reproducible data-preparation pipeline producing normalized Parquet files and an indexed SQLite database.
2. Build pure analytical modules decoupled from Plotly visualizations covering workforce, skill, salary, and trend diagnostics.
3. Implement, evaluate, and persist validated ML pipelines for salary prediction and job-role clustering alongside a gated forecasting pipeline.
4. Deliver an explainable skill-gap analyzer, Top-5 career recommender, and learning-priority engine.
5. Integrate all components into a responsive, SaaS-style Streamlit web application with ReportLab PDF export.

---

## 6. System Requirements

### Hardware (Minimum Recommended)
- Processor: Dual-core / Quad-core x64 CPU (Intel i5 / AMD Ryzen 5 or equivalent)
- RAM: 8 GB (16 GB comfortable)
- Storage: 1.5 GB free disk space (raw datasets ~125 MB, processed Parquet ~71 MB, SQLite ~346 MB, `.venv` ~400 MB)

### Software
- OS: Windows 11 (64-bit)
- Runtime: Python `3.11.9`
- Key Libraries: Streamlit `1.69+`, Pandas `2.3+`, NumPy `2.4+`, SciPy `1.17+`, PyArrow `24.0+`, Plotly `6.9+`, Scikit-learn `1.9+`, Joblib `1.6+`, SQLAlchemy `2.1+`, ReportLab `4.5+`, pytest `8.4+`

---

## 7. System Architecture

The codebase follows a clean layered architecture:
- **`data/raw/`** — Immutable source downloads (git-ignored)
- **`src/preprocessing/`** — Loading, cleaning, location/salary/skill normalization, and validation
- **`src/database/`** — Relational DDL (`schema.sql`) and `DatabaseManager` targeting SQLite (`WAL` mode)
- **`src/analytics/`** — Decoupled calculation modules + SaaS Plotly `chart_builder.py`
- **`src/models/`** — Leakage-free preprocessing, centralized evaluation, forecasting gate, salary regression, and K-Means clustering
- **`src/recommendations/`** — Skill-gap scoring, TF-IDF career recommender, learning priority engine, and explainers
- **`src/reports/`** — ReportLab vector PDF generator
- **`src/ui/`** — Cached SQLite/ML data service, CSS loader, and reusable KPI/header components
- **`pages/`** — Seven Streamlit multipage modules routed via `app.py`

---

## 8. Module Descriptions

1. **Workforce Overview** — Interactive KPI cards, ISO-3 choropleth map, role/company/country rankings, work-model donut, employment-type bar chart, coverage-gated industry table, and live multi-criteria filtering.
2. **Skill Intelligence** — Top-`N` skill demand (correctly scoped to `76,322` skill-annotated postings), technical vs. non-technical split, role/country heatmaps, sparse-matrix co-occurrence pairs, O\*NET 31.1 Hot Tech tools, and emerging-skill feasibility check.
3. **Employment Trend Prediction** — Historical posting-volume diagnostics, empirical feasibility gate blocking invalid forecasts, plus live TF-IDF + K-Means job-role clustering (`k = 12`).
4. **Salary Intelligence** — Single-currency annualized cohort exploration, validation exclusion table, P25–Median–P75 dumbbell charts, and interactive USD salary estimator (`Gradient Boosting Regressor`).
5. **Skill Gap Analyzer** — Recognized + manual skill entry, job-posting or O\*NET benchmark toggle, coverage gauge, matched vs. missing chart, and multi-role gap comparison.
6. **Career Recommendations** — Explainable Top-`N` role matches synced from Module 5 via `st.session_state`, component scores, plain-English rationales, and prioritized learning sequence.
7. **Intelligence Reports** — Generates and downloads 5 branded ReportLab PDF briefings archived under `outputs/reports/`.

---

## 9. Dataset Details & Provenance

- **NextGig-Rocks Multi-ATS Snapshot (`2026-06`, CC BY 4.0):** `112,816` raw rows × `47` cols (`106,014` retained after conservative deduplication); rich skills (`~72%`), salaries (`~47%`), experience level, and work model.
- **O\*NET 31.1 Database (`December 2026`, CC BY 4.0):** `1,016` occupations, `93,701` pivoted `essential_skills`/`transferable_skills`/`knowledge`/`software_skills` links with `IM`/`LV` scores and Hot Technology flags.
- **HeadcountLabs Tech Jobs (`2026-10-19`, ODbL 1.0 / DbCL 1.0):** `300,280` tech/software/data/AI postings × `25` cols (no skill text in public Parquet; `87,249` with pay).
- **ESCO Classification:** Bulk CSV portal requires interactive email form; EC REST API timed out after partial samples (`100` occupations / `200` skills), which were intentionally excluded from SQLite to prevent alphabetical bias.

---

## 10. Data Preprocessing

Implemented reproducibly via `prepare_dataset.py`:
- **Deduplication:** Conservative multi-key dedup removed `6,802` duplicate NextGig-Rocks rows; `0` duplicate `job_id` in HeadcountLabs.
- **Country & City Standardization:** Collapsed `USA`/`US`/`United States of America` → `United States`, `UK`/`GB` → `United Kingdom`, unicode hyphens (`\u2011`), and aliases (`Bangalore` → `Bengaluru`).
- **Salary Normalization:** Annualized only valid records in original currency (`year ×1`, `month ×12`, `week ×52`, `day ×260`, `hour ×2080`), flagging `15,000` invalid records (`12,363` unknown frequency, `2,155` missing currency, `475` non-positive, `7` inverted range).
- **Skill Normalization:** Parsed JSON skill arrays into `537,415` `job_skills` links; unified `61,265` skills (`360` exact-matched to O\*NET 31.1).

---

## 11. Algorithms

1. **Sparse Co-occurrence Matrix:** Binary posting × skill CSR matrix multiplication (`M.T @ M`) for exact, sub-second pair counts.
2. **Salary Prediction (`TransformedTargetRegressor` with `log1p/expm1`):** `TfidfVectorizer` + `TruncatedSVD` (title 35, skills 25) + `OneHotEncoder` + `StandardScaler` inside leakage-free `Pipeline`s comparing Median Baseline, Linear Regression, Random Forest Regressor, and Gradient Boosting Regressor via `GroupShuffleSplit(company_name, 80/20)`.
3. **Job-Role Clustering:** `TfidfVectorizer(1–2 grams)` + `TruncatedSVD(30)` + `Normalizer` + `MiniBatchKMeans` swept across `k ∈ {6, 8, 10, 12}` evaluated by Silhouette, Calinski-Harabasz, and Davies-Bouldin; 2D PCA projection for visualization.
4. **Demand Forecasting (Gated):** Chronological lag-feature pipeline (`t_index`, `lag_1..3`, `rolling_mean_3`) evaluating Linear Regression, Random Forest, and Gradient Boosting against naive persistence — gated by minimum months, snapshot flags, and dominant-month concentration.
5. **Career Recommendation & Learning Priority:** Weighted composite score combining demand-weighted overlap (`45%`), atomic-token TF-IDF cosine similarity (`30%`), log-normalized posting demand (`15%`), and observed experience fit (`10%`); re-normalized when experience data is missing.

---

## 12. Results & Evaluation

### Descriptive Findings
- **Top countries (`355,691` ISO-2 verified):** US `205,742` (`57.84%`), India `38,260` (`10.76%`), UK `14,833` (`4.17%`), Canada `13,120` (`3.69%`).
- **Work arrangements (`42.41%` coverage):** On-site `58.78%`, Hybrid `24.62%`, Remote `16.60%`.
- **Single-currency medians (outlier-screened annualized):** USD `$124,800` (`n=109,319`), EUR `€49,800` (`n=4,654`), INR `₹1,500,000` (`n=815`).
- **Top technical skills (`76,322` annotated postings):** Data Analysis (`4,321`), Microsoft Office (`4,188`), Microsoft Excel (`2,717`), Python (`2,304`), SQL (`1,717`), CI/CD (`1,040`).

### Machine-Learning Metrics (Held-Out Test Set, `9,121` Unseen-Employer Postings)

| Model | MAE (USD) | RMSE (USD) | Median AE (USD) | R² |
| --- | ---: | ---: | ---: | ---: |
| **Gradient Boosting Regressor** | `$19,780.83` | **`$37,624.62`** | `$11,201.61` | **`0.5022`** |
| **Random Forest Regressor** | **`$19,542.32`** | `$38,138.19` | **`$10,648.41`** | `0.4885` |
| **Linear Regression** | `$22,690.99` | `$41,812.99` | `$12,938.10` | `0.3852` |
| Median Baseline | `$33,985.37` | `$56,319.92` | `$19,418.40` | `-0.1154` |

### Job-Role Clustering (`40,000` Postings)
- Best `k = 12`: **Silhouette `0.1522`**, Calinski-Harabasz `2,137.91`, Davies-Bouldin `2.2355`. Cleanly separates Software/Data Engineering, Healthcare/Nursing, Sales, Project Management, Finance/Admin, Retail, Warehouse/Hospitality, Facilities Maintenance, and Security.

---

## 13. Limitations

- Point-in-time snapshots prohibit valid longitudinal employment or emerging-skill forecasting.
- Industry column is `98.26%` missing.
- Single-employer multi-location batches can narrow role/skill IQRs.
- Non-USD currencies are not converted without dated FX sources; USD ML estimator is scoped strictly to `multi_ats_job_postings`.
- Full ESCO v1.2 CSV requires manual email download.

---

## 14. Conclusion

TalentFlow AI delivers a rigorous, production-structured, honest B.Tech AI & Data Science platform combining modern data engineering, verified labor-market analytics, leakage-free machine learning, explainable recommendations, and executive PDF reporting — ready for academic evaluation and future longitudinal expansion.

---

## 15. References

1. NextGig-Rocks. *Multi-ATS Global Job Postings Snapshot (June 2026)*. Hugging Face (CC BY 4.0). https://huggingface.co/datasets/NextGig-Rocks/global-job-postings-multi-ats
2. U.S. Department of Labor, ETA. *O\*NET 31.1 Database (December 2026 Release)*. National Center for O\*NET Development (CC BY 4.0). https://www.onetcenter.org/database.html
3. Headcount Labs. *Tech and Software Jobs Snapshot (`2026-10-19`)*. Hugging Face (ODbL 1.0). https://huggingface.co/datasets/HeadcountLabs/tech-jobs
4. European Commission. *ESCO — European Skills, Competences, Qualifications and Occupations*. https://esco.ec.europa.eu/en/use-esco/download
5. Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.
6. Streamlit Documentation. https://docs.streamlit.io/
7. Plotly Python Open Source Graphing Library. https://plotly.com/python/
8. ReportLab PDF Library User Guide. https://docs.reportlab.com/
