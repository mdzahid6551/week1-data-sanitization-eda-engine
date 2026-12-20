Markdown<div align="center">

# 🧹 Week 1 — Automated Data Sanitization & Exploratory Data Analysis (EDA) Engine

**🔍 Modular Python Data Profiling · 🧼 Defensive Data Cleaning · 📈 Headless 300-DPI Visualizations · 🧪 Zero-Warning Verification**

*4-Week Data Science Track | Week 1 Milestone*

![Python](https://img.shields.io/badge/Python-3.14.6-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0.5-150458?style=flat-square&logo=pandas&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-3.11.1-11557C?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-48%2F48%20Passed-2ea44f?style=flat-square)
![Warnings](https://img.shields.io/badge/Warnings-0%20(-W%20error)-2ea44f?style=flat-square)

🎯 [Overview](#-1-project-overview) · 🧱 [Architecture](#-3-scope--pipeline-architecture) · 🔍 [Issues](#-4-data-quality-issues-audited) · 🔧 [Fixes](#-5-before-and-after-sanitization-logic) · 📊 [Verification](#-6-verification-results-before-vs-after) · 📸 [Evidence](#-7-eda-visualizations--evidence) · 💻 [Run It](#-9-reproducibility-checklist--local-setup) · 🚧 [Limitations](#-10-limitations)

</div>

---

## 🎯 1. Project Overview

This Week 1 milestone is a modular, reproducible **Automated Data Sanitization & Exploratory Data Analysis (EDA) Engine** built in Python with `pandas`, `numpy`, `matplotlib`, and `seaborn`. It ingests messy CSV datasets, produces structural audit profiles, applies programmatic cleaning and two-layer outlier mitigation, renders headless 300-DPI visual insights, and exports production-ready CSV outputs.

> [!IMPORTANT]
> **Project scope:** This is an educational, reproducible data-engineering and EDA pipeline built on a synthetic messy e-commerce dataset (`messy_ecommerce_sales.csv`). The raw input CSV remains completely unmodified as the audit baseline; all transformations run on immutable DataFrame copies via `df.copy()`.

### 📊 Results at a Glance

| Verification | Environment | Result |
| :--- | :--- | :--- |
| Automated unit & integration tests (`python -W error`) | 🖥️ Local (Python 3.14.6 / pandas 3.0.5) | ✅ **48/48 passed** (0 warnings) |
| Exact duplicate removal | `messy_ecommerce_sales.csv` | ✅ **3 duplicates dropped** (`23 → 20` rows) |
| Missing & placeholder cell sanitization | `messy_ecommerce_sales.csv` | ✅ **4 missing cells → 0** (`1.74% → 0.00%`) |
| Invalid date (`NaT`) handling | `ORD-1005` (`Order_Date`) | ✅ **1 `NaT` → 0** (median date imputed) |
| Figure memory leak check (27 runs) | Headless `Agg` backend (matplotlib 3.11.1) | ✅ **0 leaked figures** (`plt.get_fignums() == []`) |
| EDA visualization artifacts | `eda_outputs/` | ✅ **3 PNG charts generated** (300 DPI) |
| Combined audit report | `sanitization_audit_report.md` | ✅ **Before vs. After Markdown report exported** |

### 📦 Project Delivery

- 🧭 **Stages 1–5 — Modular Core Engine:** Decoupled modules for profiling (`data_profiler.py`), cleaning (`data_cleaner.py`), outlier mitigation (`outlier_handler.py`), and headless EDA visualization (`eda_engine.py`), wired together via the `DataSanitizationEngine` facade in `pipeline.py`.
- 🧱 **Strict Raw/Processed Separation:** Raw data (`data/raw/messy_ecommerce_sales.csv`) stays untouched; sanitized data exports cleanly to `data/processed/cleaned_ecommerce_sales.csv` with `index=False`.
- 🧪 **Zero-Warning Verification:** All 5 test suites pass under `python -W error -m unittest discover -v` with pandas 3.0+ nullable dtype and `StringDtype` safety.

---

## 📌 2. Project Objectives

1. **Dataset Ingestion & Profiling:** Load messy CSV files with strict path/format validation and generate structural summaries (`shape`, `df.info()`, missing value counts/percentages, exact duplicates, and `df.describe()` across numeric, categorical, and datetime subsets).
2. **Programmatic Data Cleaning:** Drop exact duplicates *before* imputation, normalize placeholder strings (`"none"`, `"NULL"`, `"N/A"`, `""`) to `pd.NA`, unify mixed casing and whitespace, parse and impute invalid dates (`NaT`), derive arithmetic totals (`Revenue = Units_Sold * Unit_Price`), and impute remaining nulls (median/mode).
3. **Outlier & Anomaly Mitigation:** Apply explicit domain bounds (e.g., non-negative counts/prices, realistic age range) *before* computing quartiles, then Winsorize extreme statistical outliers using Tukey IQR fences (`[Q1 - k·IQR, Q3 + k·IQR]`).
4. **Automated EDA & Visualizations:** Produce 3 publication-ready, 300-DPI PNG visualizations (`distribution.png`, `categorical_breakdown.png`, `correlation_heatmap.png`) using a headless `Agg` backend and pure-NumPy Silverman Gaussian KDE (no `scipy` dependency).
5. **Reproducible Export & Documentation:** Consolidate all stages into an object-oriented CLI/library pipeline (`pipeline.py`), export `cleaned_ecommerce_sales.csv`, and generate a complete Before vs. After Markdown audit report.

---

## 🧱 3. Scope & Pipeline Architecture

| Layer | 🎯 A · Raw Audit Baseline | 🛡️ B · Sanitized Production Output |
| :--- | :--- | :--- |
| **File Path** | `data/raw/messy_ecommerce_sales.csv` | `data/processed/cleaned_ecommerce_sales.csv` |
| **Dimensions** | `23 rows × 10 columns` | `20 rows × 10 columns` |
| **Missing Cells** | `4` (`1.74%`) + placeholders (`none`, `NULL`, `N/A`) | `0` (`0.00%`) |
| **Exact Duplicates** | `3` (`ORD-1001`, `ORD-1004`, `ORD-1014`) | `0` |
| **Mutation Policy** | Unmodified baseline | Pure copies (`df.copy()`) exported with `index=False` |

### Pipeline Stages

| Stage | Module | Core Responsibility | Audit Dataclass |
| :--- | :--- | :--- | :--- |
| **1. Raw Profiling** | `data_profiler.py` | CSV validation, `df.info()`, missingness, duplicates, `df.describe()` | `DatasetProfile` |
| **2. Data Cleaning** | `data_cleaner.py` | Placeholder normalization, canonical casing, mixed date parsing/handling, deduplication, derived products, median/mode imputation | `CleaningReport` |
| **3. Outlier Handling** | `outlier_handler.py` | Pre-quantile domain clipping & Tukey IQR Winsorization with nullable `Int64 → Float64` safety | `OutlierReport` |
| **4. Post-Sanitization Profile** | `data_profiler.py` | Re-profiles cleaned data to confirm 0 nulls, 0 duplicates, and bounded numeric ranges | `DatasetProfile` |
| **5. EDA & Visualization** | `eda_engine.py` | ID-safe feature selection, 300-DPI headless charts, deterministic insights | `EDAReport` |
| **6. Facade & Export** | `pipeline.py` | `DataSanitizationEngine` orchestrator, Markdown audit report, CSV export | `PipelineResult` |

### 🧰 Technology Stack

| Component | Version / Details |
| :--- | :--- |
| **Language Runtime** | Python 3.14.6 |
| **Data Manipulation** | `pandas` 3.0.5 (compatible with `StringDtype` & nullable `Int64`/`Float64`) |
| **Numerical Computing** | `numpy` (IQR fences & pure-NumPy Silverman Gaussian KDE) |
| **Visualization** | `matplotlib` 3.11.1 (`Agg` headless backend), `seaborn` (300 DPI export) |
| **Testing** | Python `unittest` (`python -W error -m unittest discover -v`) |
| **Version Control** | Git & GitHub |

---

## 🔍 4. Data Quality Issues Audited

> [!NOTE]
> The table below summarizes the real-world data defects intentionally present in `data/raw/messy_ecommerce_sales.csv` (`23 rows × 10 columns`) and audited during Stage 1.

| Issue Class | Preliminary Impact | Specific Examples Found in Raw CSV | Status After Pipeline |
| :--- | :--- | :--- | :--- |
| **Exact Duplicate Rows** | 🔴 High | `ORD-1001`, `ORD-1004`, and `ORD-1014` repeated (3 rows) | ✅ **Removed** (before imputation) |
| **Inconsistent Casing & Whitespace** | 🟠 Medium | `"electronics"`, `"Electronics "`, `"FURNITURE"`, `"North"`, `"north"`, `"SOUTH"`, `"UPI"`, `"upi"`, `"  rohan sharma "` | ✅ **Unified** (Title Case + `UPI` acronym) |
| **Placeholder & Missing Values** | 🟠 Medium | `"none"`, `"NULL"`, `"N/A"` strings; blank `Revenue` (`ORD-1009`) and `Customer_Age` (`ORD-1015`) | ✅ **Normalized & imputed / derived** |
| **Invalid / Mixed Dates** | 🟠 Medium | `2026-01-05`, `05/01/2026`, `2026/01/07`, `"invalid_date"` (`ORD-1005`) | ✅ **Parsed & `NaT` imputed (median date)** |
| **Domain Anomalies & Outliers** | 🔴 High | `Units_Sold = -3`, `Revenue = -4500`, `Customer_Age = -5` & `999`, spike `Revenue = 375000` (`ORD-1012`) | ✅ **Domain-clipped & IQR-capped** |

---

## 🔧 5. Before-and-After Sanitization Logic

> [!NOTE]
> Code snippets below are illustrative summaries of the defensive patterns implemented inside `data_cleaner.py` and `outlier_handler.py`.

### 5.1 🧼 Placeholder Normalization & Canonical Case Standardization

```diff
- # Raw messy strings split identical categories across charts:
- "electronics", "Electronics ", "ELECTRONICS", "upi", "UPI", "NULL", "none", "N/A"
+ # Normalized via normalize_placeholders() + standardize_text_case(case_strategy="canonical"):
+ "Electronics", "Electronics", "Electronics", "UPI", "UPI", pd.NA, pd.NA, pd.NA
5.2 🧮 Derived Arithmetic Products (Revenue = Units_Sold * Unit_Price)Diff- # Generic median imputation ignores known row-level unit economics:
- df["Revenue"] = df["Revenue"].fillna(df["Revenue"].median())
+ # Verified derive_missing_products() restores exact arithmetic values first (ORD-1009 -> 18000.0):
+ # Only triggers when complete rows show >= 80% formula agreement.
+ missing_mask = df["Revenue"].isna() & df["Units_Sold"].notna() & df["Unit_Price"].notna()
+ df.loc[missing_mask, "Revenue"] = df.loc[missing_mask, "Units_Sold"] * df.loc[missing_mask, "Unit_Price"]
5.3 📏 Two-Layer Outlier Mitigation & Pandas 3.0+ Dtype SafetyDiff- # Naive IQR computed on raw sentinels (-999, 999) distorts Q1, Q3, and IQR:
- q1, q3 = df[col].quantile([0.25, 0.75])
+ # Layer 1: Clip impossible domain sentinels FIRST (e.g., Units_Sold >= 0, Customer_Age in [0, 120])
+ # Layer 2: Winsorize using Tukey fences [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
+ # Safety: Promote nullable Int64 -> Float64 only when a fractional fence actually clips values
📊 6. Verification Results (Before vs. After)6.1 Dataset Health ComparisonMetricRaw (messy_ecommerce_sales.csv)Sanitized (cleaned_ecommerce_sales.csv)ChangeRows × Columns23 × 1020 × 10-3 exact duplicatesMissing Cells4 (1.74%)0 (0.00%)100% resolvedExact Duplicate Rows30100% removedInvalid Dates (NaT)1 (ORD-1005)0Imputed via median date6.2 Numeric Range SanitizationColumnRaw Range [Min, Max]Sanitized Range [Min, Max]Sanitization ActionUnits_Sold[-3, 15][0, 9.875]Negative clipped, upper outlier IQR-cappedUnit_Price[400, 45000][400, 43862.5]Upper tail IQR-cappedRevenue[-4500, 375000][0, 69675]ORD-1009 derived as 18000.0; spike cappedCustomer_Age[-5, 999][10.125, 57.125]Sentinels clipped & IQR-capped6.3 Test Suite Verification (python -W error)Test ModuleScope✅ Passed❌ Failed⚠️ Warningstest_data_profiler.pyLoading validation, wide df.info(), missingness, duplicates, dtype summaries1300test_data_cleaner.pyPurity, placeholder normalization, canonical casing, mixed dates, Int64→Float64, derivation1100test_outlier_handler.pyPre-quantile domain clipping, IQR capping, binary/zero-IQR skips, nullable dtype promotion800test_eda_engine.pyToken-safe ID detection, 300-DPI headless PNGs, 27-figure leak check (plt.get_fignums() == [])900test_pipeline.pyEnd-to-end DataSanitizationEngine integration, CLI errors, Before/After report700TotalFull suite (python -W error -m unittest discover -v)4800📸 7. EDA Visualizations & EvidenceAll three visualizations are generated headless (matplotlib.use("Agg")) at 300 DPI inside eda_outputs/.📈 7.1 Metric Distribution📊 7.2 Category Breakdown🔥 7.3 Correlation HeatmapHistogram + pure-NumPy Silverman Gaussian KDE for Revenue with mean and median lines.Sorted horizontal bar chart of total Revenue across canonicalized Category levels.Annotated Pearson correlation matrix (coolwarm, [-1, 1]) across numeric features.📄 Additional Evidence📝 sanitization_audit_report.md — Full 5-stage execution audit log with Before vs. After Markdown tables and deterministic business insights.🧾 data/processed/cleaned_ecommerce_sales.csv — Production-ready sanitized CSV (0 missing cells, 0 duplicates).🗂️ 8. Repository Structureweek1-data-sanitization-eda-engine/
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
💻 9. Reproducibility Checklist & Local SetupCheck Python and required packages:PowerShellpython --version
python -c "import pandas, numpy, matplotlib, seaborn; print('All dependencies ready')"
Run the full end-to-end pipeline:PowerShellpython pipeline.py data/raw/messy_ecommerce_sales.csv `
  -o data/processed/cleaned_ecommerce_sales.csv `
  --figures-dir eda_outputs `
  --report-output sanitization_audit_report.md `
  --bound Units_Sold=0: `
  --bound Unit_Price=0: `
  --bound Revenue=0: `
  --bound Customer_Age=0:120 `
  --exclude-outlier-col Order_ID
Run individual stages independently (optional):PowerShellpython data_profiler.py data/raw/messy_ecommerce_sales.csv -o profile_report.txt
python data_cleaner.py data/raw/messy_ecommerce_sales.csv -o cleaned_only.csv
python outlier_handler.py cleaned_only.csv --bound Revenue=0: -o sanitized_only.csv
python eda_engine.py sanitized_only.csv -o eda_outputs
Verify all 48 unit & integration tests with warnings treated as errors:PowerShellpython -W error -m unittest discover -v
🚧 10. LimitationsSample dataset scope: The demonstrated run uses a synthetic 23-row messy e-commerce dataset (messy_ecommerce_sales.csv) designed to exercise every anomaly class; larger real-world CSVs may require tuned IQR multipliers (-k) or explicit domain bounds.IQR Winsorization trade-off: Capping extreme values (Revenue = 375000 → 69675) protects summary statistics from distortion, but genuine bulk orders should be flagged separately if downstream modeling relies on raw tail totals.Correlation vs. causation: The Pearson correlation heatmap measures linear relationships only and does not capture non-linear or causal effects.Date imputation assumptions: Filling NaT dates with the dataset median preserves row counts, though time-series forecasting workflows should evaluate dropping or explicitly flagging imputed dates instead.👤 11. AuthorMd ZahidBCA Final-Year Student | Data Science & Software DevelopmentGitHub: @mdzahid6551Built with Python, pandas, NumPy, Matplotlib & Seaborn | Week 1 Milestone — 4-Week Data Science Track
