# TalentFlow AI — Data Quality & Readiness Report

*Generated automatically on:* `2026-12-22T06:36:45.119998+00:00`

## 1. Executive Summary

This report documents actual, verified records ingested and validated from public workforce datasets. No synthetic postings, fabricated salaries, or speculative predictions were generated.

| Table | Record Count | Notes |
| --- | ---: | --- |
| `jobs` | 406,294 | Combined cleaned postings (source-tagged) |
| `skills` | 61,265 | 52,805 extracted from jobs; 360 exact-matched to O*NET 31.1 |
| `job_skills` | 537,415 | Extracted from NextGig-Rocks `skills_required` |
| `occupations` | 1,016 | O*NET 31.1 occupations |
| `occupation_skills` | 93,701 | O*NET 31.1 essential, transferable, knowledge & software skills |
| `salary_records` | 137,269 | 122,269 valid & annualized in original currency |
| `monthly_demand` | 261 | 0 forecast-eligible rows (snapshot limitation) |

---

## 2. Dataset Provenance & Licenses

| Key | Dataset | Status | License | Source |
| --- | --- | --- | --- | --- |
| `multi_ats_job_postings` | Multi-ATS Global Job Postings Snapshot (June 2026) | `ingested` | CC BY 4.0 | https://huggingface.co/datasets/NextGig-Rocks/global-job-postings-multi-ats |
| `esco_taxonomy` | ESCO Occupation & Skills Taxonomy | `partial_api_sample` | CC BY 4.0 / Decision 2011/833/EU | https://esco.ec.europa.eu/en/use-esco/download |
| `onet_taxonomy` | O*NET 31.1 Database (December 2026 Release) | `ingested` | CC BY 4.0 | https://www.onetcenter.org/dl_files/database/db_31_1_csv.zip |
| `headcountlabs_subset` | HeadcountLabs Tech & Software Jobs Snapshot (2026-10-19) | `ingested` | ODbL 1.0 (DbCL 1.0 for database contents) | https://huggingface.co/datasets/HeadcountLabs/tech-jobs |

> **ESCO Status Note:** `partial_api_sample` — Only partial ESCO REST API JSON samples are present; excluded from integrated SQLite tables to avoid taxonomy bias. Download the full English CSV package from https://esco.ec.europa.eu/en/use-esco/download and place the CSVs in data/raw/esco/ to integrate full ESCO.

---

## 3. Deduplication & Cleaning Audit

| Source | Raw Rows | Duplicates Removed | Clean Rows Retained |
| --- | ---: | ---: | ---: |
| `multi_ats_job_postings` | 112,816 | 6,802 | 106,014 |
| `headcountlabs_subset` | 300,280 | 0 | 300,280 |

---

## 4. Per-Source Coverage & Missingness

| Metric | `headcountlabs_subset` | `multi_ats_job_postings` |
| --- | ---: | ---: |
| Clean rows | 300,280 | 106,014 |
| Unique companies | 37,436 | 13,412 |
| Unique job titles (normalized) | 146,563 | 58,138 |
| Unique countries (standardized) | 179 | 437 |
| Missing `date_posted` % | 0.00% | 81.47% |
| Missing `country` % | 12.51% | 6.73% |
| Missing salary (both min & max) % | 70.94% | 52.82% |
| Missing `skills_required` % | 100.00% | 27.97% |
| Earliest parsed date | 2006-08-03 | 2018-09-07 |
| Latest parsed date | 2026-12-10 | 2027-09-01 |
| Distinct year-months | 193 | 68 |
| Dominant month (share %) | 2026-09 (28.42%) | 2026-06 (90.83%) |

### Top 10 Standardized Countries per Source

**`headcountlabs_subset`**

| Country | Postings |
| --- | ---: |
| United States | 133,833 |
| India | 34,961 |
| United Kingdom | 9,576 |
| Canada | 8,318 |
| Germany | 6,389 |
| France | 5,902 |
| Poland | 4,380 |
| Singapore | 4,300 |
| Brazil | 3,146 |
| Spain | 3,012 |

**`multi_ats_job_postings`**

| Country | Postings |
| --- | ---: |
| United States | 71,909 |
| United Kingdom | 5,257 |
| Canada | 4,802 |
| India | 3,299 |
| France | 2,205 |
| Australia | 915 |
| Mexico | 844 |
| Germany | 804 |
| Netherlands | 618 |
| Spain | 423 |

---

## 5. Salary Data Validation

Original currency and pay frequency are preserved verbatim. Annualized columns (`annualized_min`, `annualized_max`) are computed **only in the original currency** for valid rows (`year ×1`, `month ×12`, `week ×52`, `day ×260`, `hour ×2080`). No assumed FX conversions were applied.

### Validation Status Breakdown

| Validation Flag | Records |
| --- | ---: |
| `valid` | 122,269 |
| `unknown_frequency` | 12,363 |
| `missing_currency` | 2,155 |
| `non_positive_amount` | 475 |
| `inverted_range` | 7 |

### Top Currencies (Valid Salary Records)

| Currency | Valid Records |
| --- | ---: |
| `USD` | 109,732 |
| `EUR` | 4,679 |
| `CAD` | 3,795 |
| `GBP` | 1,927 |
| `INR` | 834 |
| `JPY` | 342 |
| `PLN` | 298 |
| `AUD` | 118 |
| `BRL` | 76 |
| `RUB` | 57 |

---

## 6. Raw Schema Missing-Value Reference

### `multi_ats_job_postings` (112,816 rows × 47 columns)

| Column | Dtype | Missing % |
| --- | --- | ---: |
| `title` | `object` | 0.00% |
| `normalized_title` | `object` | 0.00% |
| `company_name` | `object` | 0.00% |
| `ats_name` | `object` | 7.58% |
| `industry` | `object` | 93.48% |
| `function` | `object` | 93.19% |
| `occupational_category` | `object` | 98.06% |
| `employment_type` | `object` | 1.30% |
| `work_model` | `object` | 22.78% |
| `schedule` | `object` | 70.61% |
| `shift` | `object` | 88.14% |
| `experience_level` | `object` | 42.30% |
| `job_level_normalized` | `object` | 49.11% |
| `years_experience_numeric` | `float64` | 99.78% |
| `education_level` | `object` | 91.06% |
| `skills_required` | `object` | 28.72% |
| `minimum_qualifications` | `object` | 22.08% |
| `preferred_qualifications` | `object` | 74.76% |
| `responsibilities` | `object` | 19.54% |
| `certifications` | `object` | 94.18% |
| `languages_required` | `object` | 92.84% |
| `salary_min` | `float64` | 54.06% |
| `salary_max` | `float64` | 58.20% |
| `salary_currency` | `object` | 52.22% |
| `salary_rate_unit` | `object` | 53.64% |
| `salary_type` | `object` | 97.04% |
| `pay_frequency` | `object` | 99.32% |
| `bonus` | `object` | 95.05% |
| `equity` | `object` | 98.10% |
| `on_target_earnings` | `object` | 98.93% |
| `benefits` | `object` | 34.86% |
| `city` | `object` | 5.53% |
| `country` | `object` | 8.29% |
| `location_resolved` | `object` | 5.53% |
| `locations` | `object` | 5.32% |
| `remote_eligibility_regions` | `object` | 68.04% |
| `latitude` | `float64` | 5.53% |
| `longitude` | `float64` | 5.53% |
| `visa_sponsorship_available` | `object` | 96.02% |
| `work_authorization_requirements` | `object` | 98.87% |
| `security_clearance` | `object` | 98.10% |
| `relocation_assistance` | `object` | 3.72% |
| `travel_required` | `object` | 3.58% |
| `travel_percentage` | `float64` | 4.44% |
| `date_posted` | `object` | 80.65% |
| `closing_date` | `object` | 85.23% |
| `job_description` | `object` | 0.00% |

### `headcountlabs_subset` (300,280 rows × 25 columns)

| Column | Dtype | Missing % |
| --- | --- | ---: |
| `job_id` | `object` | 0.00% |
| `title` | `object` | 0.00% |
| `employer_name` | `object` | 10.64% |
| `company_id` | `object` | 64.43% |
| `work_arrangement` | `object` | 70.12% |
| `employment_type` | `object` | 29.06% |
| `currentness` | `object` | 0.00% |
| `location_country` | `object` | 12.51% |
| `location_region` | `object` | 38.12% |
| `location_city` | `object` | 18.42% |
| `location_count` | `uint64` | 0.00% |
| `locations_json` | `object` | 0.00% |
| `pay_min` | `float64` | 71.01% |
| `pay_max` | `float64` | 71.46% |
| `pay_currency` | `object` | 70.94% |
| `pay_interval` | `object` | 70.94% |
| `posted_at` | `object` | 0.00% |
| `job_first_seen_at` | `object` | 0.00% |
| `job_updated_at` | `object` | 0.00% |
| `posting_url` | `object` | 0.00% |
| `application_url` | `object` | 0.00% |
| `source_type` | `object` | 1.32% |
| `source_class` | `object` | 0.00% |
| `posting_count` | `int64` | 0.00% |
| `has_description` | `int64` | 0.00% |

### `onet_occupations` (1,016 rows × 3 columns)

| Column | Dtype | Missing % |
| --- | --- | ---: |
| `O*NET-SOC Code` | `object` | 0.00% |
| `Title` | `object` | 0.00% |
| `Description` | `object` | 0.00% |

### `onet_essential_skills` (18,200 rows × 15 columns)

| Column | Dtype | Missing % |
| --- | --- | ---: |
| `O*NET-SOC Code` | `object` | 0.00% |
| `Title` | `object` | 0.00% |
| `Element ID` | `object` | 0.00% |
| `Element Name` | `object` | 0.00% |
| `Scale ID` | `object` | 0.00% |
| `Scale Name` | `object` | 0.00% |
| `Data Value` | `float64` | 0.00% |
| `N` | `int64` | 0.00% |
| `Standard Error` | `float64` | 0.00% |
| `Lower CI Bound` | `float64` | 0.00% |
| `Upper CI Bound` | `float64` | 0.00% |
| `Recommend Suppress` | `object` | 0.00% |
| `Not Relevant` | `object` | 50.00% |
| `Date` | `object` | 0.00% |
| `Domain Source` | `object` | 0.00% |

### `onet_software_skills` (31,821 rows × 7 columns)

| Column | Dtype | Missing % |
| --- | --- | ---: |
| `O*NET-SOC Code` | `object` | 0.00% |
| `Title` | `object` | 0.00% |
| `Workplace Example` | `object` | 0.00% |
| `Element ID` | `object` | 0.00% |
| `Element Name` | `object` | 0.00% |
| `Hot Technology` | `object` | 0.00% |
| `In Demand` | `object` | 0.00% |

---

## 7. Forecasting Feasibility Assessment

> [!WARNING]
> **Time-series employment trend forecasting is NOT statistically feasible with the currently acquired snapshot datasets.**

1. **NextGig-Rocks (`multi_ats_job_postings`):** Dated June 2026 point-in-time snapshot. Over 80% of postings lack `date_posted`, and ~91% of valid dates fall inside a single month (`2026-06`).
2. **HeadcountLabs (`headcountlabs_subset`):** Collected in Sep–Oct 2026 (`job_updated_at` falls entirely in `2026-10`). Although `posted_at` contains older timestamps, older filled/closed jobs were removed prior to capture, creating **severe active-listing survivorship bias** (counts appear to grow exponentially toward Sep–Oct 2026).
3. **Decision:** Every row in `monthly_demand` is explicitly flagged `forecast_eligible = 0`. Module 3 (**Employment Trend Prediction**) must disclose this limitation and **must not** fit or display misleading future hiring forecasts until true multi-month longitudinal snapshots are collected.

---

## 8. Module Readiness Matrix

| Module | Readiness | Basis |
| --- | --- | --- |
| 1. Workforce Overview | **Ready** | 406,294 real postings across 2 sources with standardized countries, roles, ATS & work models |
| 2. Skill Intelligence | **Ready** | NextGig-Rocks extracted skills unified with O*NET 31.1 taxonomy & Hot Technology flags |
| 3. Employment Trend Prediction | **Blocked (Feasibility Gated)** | Snapshot & survivorship-bias limitation — longitudinal monthly snapshots required |
| 4. Salary Intelligence | **Ready (Currency-Segmented)** | Large valid salary cohorts in USD/EUR/CAD/GBP/INR; analyze within currency or add dated FX table |
| 5. Skill Gap Analyzer | **Ready (O*NET-Backed)** | O*NET 31.1 occupations + importance/level scores + software skills; ESCO CSV optional upgrade |
| 6. Career Recommendations | **Ready (O*NET-Backed)** | Rich occupation-to-skill matrix + observed demand counts from real postings |
| 7. Intelligence Reports | **Ready** | Full provenance, license, validation, and caveat metrics available for ReportLab PDFs |
