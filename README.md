Markdown
# 🧹 Week 1 — Automated Data Sanitization & Exploratory Data Analysis (EDA) Engine

**Modular Python Data Pipeline · Automated Profiling · Defensive Data Cleaning · Headless 300-DPI Visualizations · Zero-Warning Test Suite**

*4-Week Data Science Track | Week 1 Milestone*

🎯 [Overview](#-1-project-overview) · 🧱 [Architecture](#-3-pipeline-architecture) · 🔍 [Data Issues](#-4-data-quality-issues-audited) · 🔧 [Remediation](#-5-sanitization--cleaning-logic) · 📊 [Results](#-6-verified-results-before-vs-after) · 📸 [Visualizations](#-7-eda-visualizations--evidence) · 🗂️ [Structure](#-8-repository-structure) · 💻 [Run It](#-9-how-to-run) · 🚧 [Limitations](#-10-limitations)

---

## 🎯 1. Project Overview

This Week 1 milestone is a modular, reproducible **Automated Data Sanitization & Exploratory Data Analysis (EDA) Engine** built in Python using `pandas`, `numpy`, `matplotlib`, and `seaborn`. It ingests messy, real-world CSV datasets, generates structural profiles, performs programmatic cleaning and outlier mitigation, exports production-ready CSV outputs, and generates 300-DPI visual insights—all without mutating raw input files.

> **Important:** The raw dataset (`data/raw/messy_ecommerce_sales.csv`) remains untouched as the audit baseline. All transformations run on immutable DataFrame copies via `df.copy()` and export cleanly to `data/processed/cleaned_ecommerce_sales.csv`.

### 📊 Results at a Glance

| Verification | Environment | Result |
| :--- | :--- | :--- |
| Automated unit & integration tests (`python -W error`) | Local (Python 3.14.6 / pandas 3.0.5) | ✅ **48/48 passed** (0 warnings) |
| Duplicate removal | `messy_ecommerce_sales.csv` | ✅ **3 exact duplicates dropped** (`23 → 20` rows) |
| Missing & placeholder cell sanitization | `messy_ecommerce_sales.csv` | ✅ **4 missing cells → 0** (`1.74% → 0.00%`) |
| Figure memory leak check (27 runs) | Headless `Agg` backend (matplotlib 3.11.1) | ✅ **0 leaked figures** (`plt.get_fignums() == []`) |
| EDA visualization artifacts | `eda_outputs/` | ✅ **3 high-DPI (300 DPI) PNG charts generated** |
| Combined audit report | `sanitization_audit_report.md` | ✅ **Before vs. After Markdown report exported** |

---

## 📌 2. Project Objectives

1. **Dataset Ingestion & Profiling:** Load messy CSV datasets safely and produce structural summaries (`shape`, `df.info()`, missing value counts/percentages, exact duplicates, and `df.describe()` across numeric, categorical, and datetime columns).
2. **Programmatic Data Cleaning:** Remove exact duplicate rows *before* imputation, normalize placeholder strings (`"none"`, `"NULL"`, `"N/A"`, `""`) to `pd.NA`, standardize mixed casing/whitespace, parse and impute invalid dates (`NaT`), derive arithmetic totals (`Revenue = Units_Sold * Unit_Price`), and impute remaining nulls (median/mode).
3. **Outlier & Anomaly Mitigation:** Apply explicit domain bounds (e.g., non-negative sales/prices) *before* computing quartiles, then Winsorize extreme statistical outliers using Tukey IQR fences (`[Q1 - k·IQR, Q3 + k·IQR]`).
4. **Automated EDA & Visualization:** Generate 3 publication-ready, 300-DPI PNG visualizations (`distribution.png`, `categorical_breakdown.png`, `correlation_heatmap.png`) using a headless `Agg` backend and pure-NumPy Silverman Gaussian KDE (no `scipy` required).
5. **Reproducible Export & Verification:** Consolidate all stages into an object-oriented `DataSanitizationEngine` facade in `pipeline.py`, export `cleaned_ecommerce_sales.csv` without row indices, and verify all modules with strict `-W error` unit/integration tests.

---

## 🧱 3. Pipeline Architecture

The engine is organized into four decoupled, pure-function modules orchestrated by a single facade class (`DataSanitizationEngine` in `pipeline.py`):

| Stage | Module | Responsibility | Key Output / Audit Dataclass |
| :--- | :--- | :--- | :--- |
| **1. Raw Profiling** | `data_profiler.py` | CSV loading, schema validation, `df.info()`, missingness, duplicates, `df.describe()` | `DatasetProfile` |
| **2. Data Cleaning** | `data_cleaner.py` | Placeholder normalization, canonical casing, mixed date parsing/handling, deduplication, derived arithmetic products, median/mode imputation | `CleaningReport` |
| **3. Outlier Handling** | `outlier_handler.py` | Domain bound clipping (pre-quantile) and Tukey IQR Winsorization with nullable `Int64 → Float64` promotion | `OutlierReport` |
| **4. Post-Sanitization Profile** | `data_profiler.py` | Re-profiles cleaned data to verify 0 nulls, 0 duplicates, and bounded numeric ranges | `DatasetProfile` |
| **5. EDA & Visualization** | `eda_engine.py` | Automatic ID-safe feature selection, 300-DPI headless chart rendering, and deterministic insights | `EDAReport` |
| **6. Orchestration & Export** | `pipeline.py` | End-to-end execution, Markdown Before/After audit report, and CSV export (`index=False`) | `PipelineResult` |

### 🧰 Technology Stack

| Component | Version / Details |
| :--- | :--- |
| **Language Runtime** | Python 3.14.6 |
| **Data Manipulation** | `pandas` 3.0.5 (compatible with `StringDtype` & nullable `Int64`/`Float64`) |
| **Numerical Computing** | `numpy` (used for IQR fences and pure-NumPy Silverman Gaussian KDE) |
| **Visualization** | `matplotlib` 3.11.1 (`Agg` headless backend), `seaborn` (300 DPI export) |
| **Testing** | Python `unittest` (`python -W error -m unittest discover -v`) |
| **Version Control** | Git & GitHub |

---

## 🔍 4. Data Quality Issues Audited (`messy_ecommerce_sales.csv`)

The raw input dataset (`23 rows × 10 columns`) contained realistic real-world data corruption:

| Issue Category | Specific Examples Found in Raw Data | Impact if Unhandled |
| :--- | :--- | :--- |
| **Exact Duplicates** | `ORD-1001`, `ORD-1004`, and `ORD-1014` repeated (3 duplicate rows) | Skews sums, averages, medians, and modes |
| **Inconsistent Casing & Whitespace** | `"electronics"`, `"Electronics "`, `"FURNITURE"`, `"North"`, `"north"`, `"SOUTH"`, `"UPI"`, `"upi"`, `"  rohan sharma "` | Splits identical categories into separate bars in EDA charts |
| **Placeholder & Missing Values** | `"none"`, `"NULL"`, `"N/A"` in text columns; blank `Revenue` (`ORD-1009`) and `Customer_Age` (`ORD-1015`) | Corrupts categorical mode calculations and breaks numeric aggregations |
| **Invalid / Mixed Dates** | `2026-01-05`, `05/01/2026`, `2026/01/07`, and `"invalid_date"` (`ORD-1005`) | Produces `NaT` nulls and breaks chronological sorting |
| **Domain Anomalies & Outliers** | Negative `Units_Sold` (`-3`), `Revenue` (`-4500`), `Customer_Age` (`-5`); sentinel `Customer_Age = 999`; extreme spike `Revenue = 375000` (`ORD-1012`) | Heavily distorts means, variance, histograms, and correlation matrices |

---

## 🔧 5. Sanitization & Cleaning Logic

1. **Pure / Immutable Execution:** Every transform starts with `df = df.copy()` and avoids chained assignment or `inplace=True`, keeping caller DataFrames untouched.
2. **Placeholder Normalization (`normalize_placeholders`):** Strips whitespace and converts `{"nan", "none", "null", "n/a", ""}` (case-insensitive) to `pd.NA` across `StringDtype`, `object`, and `CategoricalDtype` columns *before* deduplication and mode imputation.
3. **Canonical Case Standardization (`standardize_text_case`):** Defaults to `case_strategy="canonical"`, unifying mixed casing (e.g., `"electronics"` / `"FURNITURE"` → `"Electronics"`, `"Furniture"`; `"upi"` / `"UPI"` → `"UPI"` via `DEFAULT_UPPER_ACRONYMS`) while preserving ID columns (`Order_ID`).
4. **Deduplication Before Imputation:** Exact duplicate rows are dropped *first* so repeated records do not skew numeric medians or categorical modes.
5. **Conservative Date Parsing & `NaT` Handling:** Parses mixed date formats with `pd.to_datetime(..., format="mixed", errors="coerce")` and fills remaining `NaT` values using the median date (configurable via `--date-missing-strategy`).
6. **Derived Arithmetic Products (`derive_missing_products`):** Infers and validates `Revenue = Units_Sold * Unit_Price` (`>= 80%` agreement on complete rows) to fill `ORD-1009`'s missing `Revenue` as **`18000.0`** before falling back to median imputation.
7. **Two-Layer Outlier Mitigation (`outlier_handler.py`):**
   - **Layer 1 (`clip_domain_bounds`):** Clamps impossible sentinels (`-999`, `999`, negative counts) *before* calculating `Q1`, `Q3`, and `IQR`.
   - **Layer 2 (`cap_iqr_outliers`):** Winsorizes extreme outliers using Tukey fences `[Q1 - 1.5·IQR, Q3 + 1.5·IQR]`, skipping binary flags, IDs, and zero-IQR columns.
   - **Nullable Dtype Safety:** Promotes nullable `Int64` columns to `Float64` *only* when a fractional fence actually clips values (`cast_to_float=True`).

---

## 📊 6. Verified Results (Before vs. After)

### Dataset Health Summary

| Metric | Raw (`messy_ecommerce_sales.csv`) | Sanitized (`cleaned_ecommerce_sales.csv`) | Change |
| :--- | :--- | :--- | :--- |
| **Rows × Columns** | `23 × 10` | `20 × 10` | `-3` duplicate rows |
| **Missing Cells** | `4` (`1.74%`) | `0` (`0.00%`) | `100%` resolved |
| **Exact Duplicate Rows** | `3` | `0` | `100%` removed |
| **Invalid Dates (`NaT`)** | `1` (`ORD-1005`) | `0` | Imputed via median date |

### Numeric Range Sanitization

| Column | Raw Range `[Min, Max]` | Sanitized Range `[Min, Max]` | Notes |
| :--- | :--- | :--- | :--- |
| `Units_Sold` | `[-3, 15]` | `[0, 9.875]` | Negative clipped, upper outlier IQR-capped |
| `Unit_Price` | `[400, 45000]` | `[400, 43862.5]` | Upper tail IQR-capped |
| `Revenue` | `[-4500, 375000]` | `[0, 69675]` | `ORD-1009` derived as `18000.0`; spike capped |
| `Customer_Age` | `[-5, 999]` | `[10.125, 57.125]` | Sentinels clipped & IQR-capped |

---

## 📸 7. EDA Visualizations & Evidence

All three visualizations are generated headless (`matplotlib.use("Agg")`) at **300 DPI** inside `eda_outputs/`:

1. **`eda_outputs/distribution.png`** — Histogram + pure-NumPy Silverman Gaussian KDE of the primary metric (`Revenue`) with mean and median reference lines.
2. **`eda_outputs/categorical_breakdown.png`** — Sorted horizontal bar chart comparing total `Revenue` across canonicalized `Category` levels with value labels.
3. **`eda_outputs/correlation_heatmap.png`** — Annotated Pearson correlation heatmap (`coolwarm`, `[-1, 1]`) across non-constant, non-ID numeric features.
4. **`sanitization_audit_report.md`** — Full 5-stage execution audit log with Before vs. After Markdown tables and deterministic business insights.

---

## 🗂️ 8. Repository Structure

```text
week1-data-sanitization-eda-engine/
├── data/
│   ├── raw/
│   │   └── messy_ecommerce_sales.csv       # Original untouched messy dataset
│   └── processed/
│       └── cleaned_ecommerce_sales.csv     # Production-ready sanitized CSV (0 nulls, 0 dupes)
├── eda_outputs/
│   ├── distribution.png                    # 300-DPI Histogram + KDE plot
│   ├── categorical_breakdown.png           # 300-DPI Category breakdown bar chart
│   └── correlation_heatmap.png             # 300-DPI Numeric correlation heatmap
├── data_profiler.py                        # Stage 1 & 4: Schema, missingness, and summary profiling
├── data_cleaner.py                         # Stage 2: Pure cleaning, casing, dates, and derivation
├── outlier_handler.py                      # Stage 3: Domain bound clipping & Tukey IQR Winsorization
├── eda_engine.py                           # Stage 5: Headless 300-DPI plots & insight extraction
├── pipeline.py                             # End-to-end DataSanitizationEngine facade & CLI
├── sanitization_audit_report.md            # Generated Before/After Markdown audit report
├── test_data_profiler.py                   # Unit tests for profiling
├── test_data_cleaner.py                    # Unit tests for cleaning & pandas 3.0 dtype safety
├── test_outlier_handler.py                 # Unit tests for domain clipping & IQR capping
├── test_eda_engine.py                      # Unit tests for plotting & figure-leak checks
├── test_pipeline.py                        # End-to-end integration tests
├── .gitignore                              # Excludes __pycache__/ and *.pyc
└── README.md                               # Project documentation
💻 9. How to Run
Prerequisites
Python 3.10+ (verified on Python 3.14.6)

Dependencies: pandas, numpy, matplotlib, seaborn

1. Run the Full End-to-End Pipeline
PowerShell
python pipeline.py data/raw/messy_ecommerce_sales.csv `
  -o data/processed/cleaned_ecommerce_sales.csv `
  --figures-dir eda_outputs `
  --report-output sanitization_audit_report.md `
  --bound Units_Sold=0: `
  --bound Unit_Price=0: `
  --bound Revenue=0: `
  --bound Customer_Age=0:120 `
  --exclude-outlier-col Order_ID
2. Run Individual Stages (Optional)
PowerShell
python data_profiler.py data/raw/messy_ecommerce_sales.csv -o profile_report.txt
python data_cleaner.py data/raw/messy_ecommerce_sales.csv -o cleaned_only.csv
python outlier_handler.py cleaned_only.csv --bound Revenue=0: -o sanitized_only.csv
python eda_engine.py sanitized_only.csv -o eda_outputs
3. Run the Full Test Suite (Warnings Treated as Errors)
PowerShell
python -W error -m unittest discover -v
🚧 10. Limitations
Sample Dataset Scope: The demonstrated run uses a synthetic 23-row messy e-commerce dataset (messy_ecommerce_sales.csv) designed to exercise every anomaly class; larger real-world CSVs may require tuned IQR multipliers (-k) or explicit domain bounds.

IQR Winsorization Trade-off: Capping extreme values (Revenue = 375000 → 69675) protects statistical summaries from distortion, but genuine high-value bulk orders should be flagged separately if downstream modeling relies on raw tail totals.

Correlation vs. Causation: The Pearson correlation heatmap measures linear relationships only and does not capture non-linear or causal patterns.

Date Imputation Assumptions: Filling NaT dates with the dataset median preserves row counts for downstream analysis, though time-series forecasting workflows should evaluate dropping or explicitly flagging imputed dates instead.

👤 11. Author
Md Zahid

BCA Final-Year Student | Data Science & Software Development

GitHub: @mdzahid6551

Built with Python, pandas, NumPy, Matplotlib & Seaborn | Week 1 Milestone — 4-Week Data Science Track
