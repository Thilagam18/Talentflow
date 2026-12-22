# TalentFlow AI — Project Presentation Outline (10–12 Slides)

## Slide 1: Title Slide
- **TalentFlow AI** — *Workforce Skill Demand and Employment Trend Intelligence*
- B.Tech Artificial Intelligence & Data Science Mini Project
- Stack: Python · Streamlit · SQLite · Plotly · Scikit-learn · ReportLab

## Slide 2: Problem & Motivation
- Job seekers and universities face fragmented ATS listings, noisy job titles, and unverified advice.
- Many student dashboards use dummy data, mix currencies blindly, or run invalid forecasts on single snapshots.
- **Need:** An honest, reproducible, dataset-grounded workforce intelligence platform.

## Slide 3: Proposed Solution
- Ingests **`406,294` real public job postings** + **`1,016` O\*NET 31.1 occupations**.
- Strict provenance, currency/unit normalization, leakage-free ML, and empirical forecasting gates.
- Interactive 7-module SaaS web application with on-demand PDF intelligence briefings.

## Slide 4: System Architecture
- **Raw Layer:** Immutable public datasets (`NextGig-Rocks`, `O*NET 31.1`, `HeadcountLabs`) + SHA-256 manifest.
- **Data Layer:** Reproducible `prepare_dataset.py` → Parquet + indexed SQLite (`WAL` mode).
- **Logic Layer:** Decoupled `analytics/`, `models/`, `recommendations/`, and `reports/`.
- **UI Layer:** Streamlit `st.navigation` with caching (`@st.cache_data` / `@st.cache_resource`).

## Slide 5: Data Engineering & Integrity
- Removed `6,802` conservative duplicates; standardized countries/cities/work models.
- Flagged `15,000` unreliable salary records without destroying raw data (`122,269` valid annualized).
- **Key catch:** Active-listing survivorship bias & `81.5%` missing dates block honest trend forecasting — enforced in code (`forecast_eligible = 0`).

## Slide 6: Seven Application Modules
1. Workforce Overview (KPIs, ISO-3 map, filters)
2. Skill Intelligence (Top skills, heatmaps, sparse co-occurrence, O\*NET)
3. Employment Trend Prediction (Feasibility gate + K-Means role clusters)
4. Salary Intelligence (Single-currency cohorts + live USD estimator)
5. Skill Gap Analyzer (Matched vs. missing + multi-role comparison)
6. Career Recommendations (Top-5 explainable matches + learning roadmap)
7. Intelligence Reports (5 downloadable ReportLab vector PDFs)

## Slide 7: Algorithms & ML Evaluation
- **Salary Regression (`GroupShuffleSplit` by company; `33,721` train / `9,121` test):**
  - Gradient Boosting Regressor: **`R² = 0.5022`**, **`RMSE = $37,625`** (`-33.2%` vs. baseline)
  - Random Forest Regressor: `R² = 0.4885`, `MAE = $19,542`
  - Linear Regression: `R² = 0.3852`, `RMSE = $41,813`
- **Role Clustering:** TF-IDF + SVD(30) + MiniBatchKMeans (`k = 12`, Silhouette `0.1522`).
- **Recommendation:** Weighted overlap (`45%`) + TF-IDF cosine (`30%`) + log demand (`15%`) + experience fit (`10%`).

## Slide 8: Live Demo Workflow (Suggested 4-Minute Walkthrough)
1. **Overview:** Filter to `India` + `Hybrid` / `Remote` → show map and roles update live.
2. **Skills:** Open Technical vs. Non-Technical split + Co-occurrence + O\*NET Hot Tech.
3. **Salary:** Switch `USD` → `INR` (never mixed!), then run live USD Estimator.
4. **Guidance:** Enter `Python, SQL, Excel` in Module 5 → show gap gauge → switch to Module 6 for Top-5 matches & learning roadmap.
5. **Reports:** Download **Personal Skill-Gap PDF** live.

## Slide 9: Key Verified Insights
- Top countries: US (`57.8%`), India (`10.8%`), UK (`4.2%`), Canada (`3.7%`).
- Work models (where stated): On-site `58.8%`, Hybrid `24.6%`, Remote `16.6%`.
- Single-currency medians: USD `$124,800`, EUR `€49,800`, INR `₹1,500,000`.
- High-priority skill gap example for `Data Analyst` (given Python/SQL/Excel): **`Microsoft Power BI`** (`65.5%` of postings, O\*NET Hot Tech).

## Slide 10: Limitations & Future Scope
- **Limitations:** Snapshot survivorship bias, `98.26%` missing `industry`, manual ESCO CSV download, no FX conversion.
- **Future Scope:** Automated monthly snapshot collection for true forecasting, full ESCO v1.2 crosswalk, dated FX tables, optional `spaCy` raw-text skill extraction.

## Slide 11: Conclusion & Q&A
- End-to-end, rigorously tested (`pytest` + `AppTest` + 5 verified PDFs), honest AI platform ready for deployment or academic evaluation.
