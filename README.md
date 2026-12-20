Markdown<div align="center">

<!-- Header -->
<h1>🧹 Automated Data Sanitization &amp; Exploratory Data Analysis (EDA) Engine</h1>

<p>
  <strong>🔍 Modular Schema Profiling</strong> ·
  <strong>🧼 Defensive Data Cleaning</strong> ·
  <strong>🛡️ Two-Layer Outlier Mitigation</strong> ·
  <strong>📊 Headless 300-DPI Visualizations</strong> ·
  <strong>🧪 Zero-Warning Verification</strong>
</p>

<p><em>4-Week Data Science Track &nbsp;|&nbsp; Week 1 Capstone Milestone</em></p>

<p>
  <a href="https://github.com/mdzahid6551/week1-data-sanitization-eda-engine">
    <img src="https://img.shields.io/badge/Python-3.14.6-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.14.6" />
  </a>
  <img src="https://img.shields.io/badge/pandas-3.0.5-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas 3.0.5" />
  <img src="https://img.shields.io/badge/NumPy-KDE%20%26%20IQR-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/matplotlib-3.11.1-11557C?style=for-the-badge" alt="matplotlib 3.11.1" />
  <img src="https://img.shields.io/badge/Tests-48%2F48%20Passing-2ea44f?style=for-the-badge&logo=checkmarx&logoColor=white" alt="48/48 Tests Passing" />
  <img src="https://img.shields.io/badge/Warnings-0%20(-W%20error)-2ea44f?style=for-the-badge" alt="0 Warnings" />
</p>

<p>
  <a href="#-1-project-overview"><strong>Overview</strong></a> &nbsp;·&nbsp;
  <a href="#-2-system-architecture--data-flow"><strong>Architecture</strong></a> &nbsp;·&nbsp;
  <a href="#-3-audited-data-defects"><strong>Data Audit</strong></a> &nbsp;·&nbsp;
  <a href="#-4-defensive-remediation-before-vs-after"><strong>Fixes</strong></a> &nbsp;·&nbsp;
  <a href="#-5-verification--benchmark-results"><strong>Results</strong></a> &nbsp;·&nbsp;
  <a href="#-6-eda-visualizations--evidence"><strong>Visuals</strong></a> &nbsp;·&nbsp;
  <a href="#-8-quickstart--reproducibility"><strong>Run It</strong></a>
</p>

</div>

---

## 🎯 1. Project Overview

An end-to-end, reproducible **Automated Data Sanitization & Exploratory Data Analysis (EDA) Engine** built with `pandas`, `numpy`, `matplotlib`, and `seaborn`. Designed with strict immutability and auditability, the pipeline transforms raw, corrupted CSV files into analysis-ready datasets alongside publication-grade 300-DPI charts and a structured Before vs. After Markdown audit report.

> [!IMPORTANT]
> **Immutable Baseline Guarantee:** The raw source dataset (`data/raw/messy_ecommerce_sales.csv`) is never modified in place. Every pipeline stage operates on isolated copies (`df.copy()`) and writes sanitized output strictly to `data/processed/cleaned_ecommerce_sales.csv` (`index=False`).

### ⚡ Key Performance Highlights

| Rows Sanitized | Missing Cells Resolved | Duplicates Dropped | Unit & Integration Tests | Figure Memory Leaks | Export Resolution |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`23 → 20`** | **`4 → 0`** *(1.74% → 0.00%)* | **`3 → 0`** *(100% removed)* | **`48 / 48`** *(`-W error`)* | **`0`** *(27-run check)* | **`300 DPI`** *(headless `Agg`)* |

---

## 🧱 2. System Architecture & Data Flow

The engine follows a **Facade Pattern** (`DataSanitizationEngine` in `pipeline.py`) that orchestrates four decoupled, single-responsibility modules without duplicating logic. Every stage emits an immutable `@dataclass(frozen=True)` audit object.

```text
  data/raw/messy_ecommerce_sales.csv (23 rows x 10 cols)
                         │
                         ▼
       ┌─────────────────────────────────────┐
       │  Stage 1 · data_profiler.py         │ ──► DatasetProfile (Raw)
       │  Shape · info() · Nulls · Dupes     │
       └─────────────────┬───────────────────┘
                         ▼
       ┌─────────────────────────────────────┐
       │  Stage 2 · data_cleaner.py          │ ──► CleaningReport
       │  Placeholders · Case · Dates ·      │
       │  Dedup · Revenue Derivation · Mode  │
       └─────────────────┬───────────────────┘
                         ▼
       ┌─────────────────────────────────────┐
       │  Stage 3 · outlier_handler.py       │ ──► OutlierReport
       │  Domain Clipping ──► IQR Capping    │
       └─────────────────┬───────────────────┘
                         ▼
       ┌─────────────────────────────────────┐
       │  Stage 4 · data_profiler.py         │ ──► DatasetProfile (Clean)
       │  Verify 0 nulls, 0 dupes, bounds    │
       └─────────────────┬───────────────────┘
                         ▼
       ┌─────────────────────────────────────┐
       │  Stage 5 · eda_engine.py            │ ──► EDAReport + 3 PNGs
       │  Headless Agg · NumPy KDE · Heatmap │
       └─────────────────┬───────────────────┘
                         ▼
        ┌────────────────┴────────────────┐
        ▼                                 ▼
  cleaned_ecommerce_sales.csv     sanitization_audit_report.md
  (20 rows, 0 nulls, 0 dupes)     (Full Before/After Audit Log)
Module BreakdownStageModulePrimary APIOutput ContractKey Engineering Detail1 & 4data_profiler.pyload_dataset(), profile_dataframe()DatasetProfileWide df.info() capture via StringIO, safe zero-row handling, pandas 3.0 dtype selection2data_cleaner.pyclean_data()CleaningReportDeduplication before imputation; Int64 → Float64 promotion on fractional medians3outlier_handler.pyhandle_outliers()OutlierReportDomain clipping before Tukey quantiles; skips binary flags & zero-IQR columns5eda_engine.pyrun_eda()EDAReportPure-NumPy Silverman KDE (no scipy); token-safe is_id_like_column() guard6pipeline.pyDataSanitizationEnginePipelineResultUnified CLI + library facade exporting CSV, 3 charts, and Markdown report🔍 3. Audited Data Defects (messy_ecommerce_sales.csv)[!NOTE]The raw dataset (23 rows × 10 columns) intentionally models five common real-world data failure modes discovered during Stage 1 profiling.Defect ClassSeverityRaw Examples ObservedDownstream RiskStatusExact Duplicates🔴 HighORD-1001, ORD-1004, ORD-1014 repeated (3 rows)Inflates revenue totals, skews medians & modes✅ ResolvedMixed Casing & Whitespace🟠 Medium"electronics", "Electronics ", "FURNITURE", "north", "SOUTH", "upi"Splits identical categories into fragmented chart bars✅ ResolvedPlaceholders & Nulls🟠 Medium"none", "NULL", "N/A"; blank Revenue (ORD-1009) & Customer_Age (ORD-1015)Breaks numeric aggregations and poisons mode calculations✅ ResolvedCorrupted / Mixed Dates🟠 Medium2026-01-05, 05/01/2026, 2026/01/07, "invalid_date" (ORD-1005)Produces NaT nulls and breaks chronological sorting✅ ResolvedSentinels & Extreme Outliers🔴 HighUnits_Sold = -3, Revenue = -4500, Customer_Age = -5 / 999, spike Revenue = 375000Heavily distorts mean, standard deviation, and correlations✅ Resolved🔧 4. Defensive Remediation (Before vs. After)4.1 🧼 Canonical Text & Placeholder NormalizationDiff- # Raw messy strings fragment groupby() and EDA charts:
- "electronics", "Electronics ", "FURNITURE", "north", "UPI", "upi", "none", "NULL", "N/A"
+ # normalize_placeholders() + standardize_text_case(case_strategy="canonical"):
+ "Electronics", "Electronics", "Furniture", "North", "UPI", "UPI", pd.NA, pd.NA, pd.NA
4.2 🧮 Formula-Verified Missing Value Derivation (ORD-1009)Diff- # Naive median imputation ignores known unit economics:
- df["Revenue"] = df["Revenue"].fillna(df["Revenue"].median())
+ # derive_missing_products() verifies >= 80% agreement on complete rows first:
+ # ORD-1009 (Units_Sold=1, Unit_Price=18000) -> derived Revenue = 18000.0
+ missing = df["Revenue"].isna() & df["Units_Sold"].notna() & df["Unit_Price"].notna()
+ df.loc[missing, "Revenue"] = df.loc[missing, "Units_Sold"] * df.loc[missing, "Unit_Price"]
4.3 🛡️ Pre-Quantile Domain Clipping & IQR WinsorizationDiff- # Computing IQR directly on sentinels (-999, 999) ruins Tukey fences:
- q1, q3 = df[col].quantile([0.25, 0.75])
+ # Layer 1: Clamp physical impossibilities (Units_Sold >= 0, Customer_Age in [0, 120])
+ # Layer 2: Winsorize continuous metrics to [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
+ # Safety: Promote nullable Int64 -> Float64 only when fractional fences clip values
📊 5. Verification & Benchmark Results5.1 Dataset Transformation SummaryMetricRaw (messy_ecommerce_sales.csv)Sanitized (cleaned_ecommerce_sales.csv)DeltaDimensions23 rows × 10 cols20 rows × 10 cols-3 exact duplicatesMissing Cells4 (1.74%)0 (0.00%)100% resolvedExact Duplicate Rows30100% removedInvalid Dates (NaT)1 (ORD-1005)0Imputed via median date5.2 Numeric Range BoundingFeatureRaw [Min, Max]Sanitized [Min, Max]Applied ControlUnits_Sold[-3, 15][0, 9.875]Domain clip >= 0 + IQR WinsorizationUnit_Price[400, 45000][400, 43862.5]Upper tail IQR WinsorizationRevenue[-4500, 375000][0, 69675]ORD-1009 derived (18000.0) + spike cappedCustomer_Age[-5, 999][10.125, 57.125]Sentinel clip [0, 120] + IQR Winsorization5.3 Automated Test Suite (python -W error -m unittest discover -v)Test SuiteCoverage FocusPassedFailedWarningstest_data_profiler.pyPath/CSV validation, wide df.info(), missingness, duplicates, dtype summaries1300test_data_cleaner.pyImmutability, placeholders, canonical case, mixed dates, Int64→Float64, derivation1100test_outlier_handler.pyPre-quantile bounds, IQR capping, binary/zero-IQR skips, nullable dtype promotion800test_eda_engine.pyToken-safe ID guards, 300-DPI PNGs, 27-figure leak check (plt.get_fignums() == [])900test_pipeline.pyEnd-to-end DataSanitizationEngine integration, CLI errors, Before/After report700TotalFull Suite (Python 3.14.6 · pandas 3.0.5 · matplotlib 3.11.1)4800📸 6. EDA Visualizations & Evidence[!TIP]Click any chart below to inspect the full-resolution 300-DPI PNG exported by eda_engine.py under the headless Agg backend.📝 Full Before/After Audit Report (sanitization_audit_report.md)🧾 Production-Ready CSV (data/processed/cleaned_ecommerce_sales.csv)🗂️ 7. Repository Structureweek1-data-sanitization-eda-engine/
├── data/
│   ├── raw/
│   │   └── messy_ecommerce_sales.csv       # Original untouched messy dataset (23 rows)
│   └── processed/
│       └── cleaned_ecommerce_sales.csv     # Production-ready sanitized CSV (20 rows, 0 nulls)
├── eda_outputs/
│   ├── distribution.png                    # 300-DPI Histogram + Gaussian KDE
│   ├── categorical_breakdown.png           # 300-DPI Category breakdown bar chart
│   └── correlation_heatmap.png             # 300-DPI Pearson correlation heatmap
├── data_profiler.py                        # Stage 1 & 4: Schema & summary profiling
├── data_cleaner.py                         # Stage 2: Cleaning, casing, dates & derivation
├── outlier_handler.py                      # Stage 3: Domain bounds & IQR Winsorization
├── eda_engine.py                           # Stage 5: Headless 300-DPI charts & insights
├── pipeline.py                             # DataSanitizationEngine facade & CLI
├── sanitization_audit_report.md            # Generated Before/After Markdown audit log
├── test_data_profiler.py                   # Unit tests: profiling (13)
├── test_data_cleaner.py                    # Unit tests: cleaning & pandas 3.0 safety (11)
├── test_outlier_handler.py                 # Unit tests: outlier mitigation (8)
├── test_eda_engine.py                      # Unit tests: EDA & figure-leak checks (9)
├── test_pipeline.py                        # Integration tests: full pipeline (7)
├── .gitignore                              # Excludes __pycache__/ and *.pyc
└── README.md                               # Project documentation
💻 8. Quickstart & ReproducibilityPowerShell# 1. Verify environment dependencies
python --version
python -c "import pandas, numpy, matplotlib, seaborn; print('Ready!')"

# 2. Run the complete end-to-end pipeline
python pipeline.py data/raw/messy_ecommerce_sales.csv `
  -o data/processed/cleaned_ecommerce_sales.csv `
  --figures-dir eda_outputs `
  --report-output sanitization_audit_report.md `
  --bound Units_Sold=0: `
  --bound Unit_Price=0: `
  --bound Revenue=0: `
  --bound Customer_Age=0:120 `
  --exclude-outlier-col Order_ID

# 3. Execute all 48 unit & integration tests (warnings treated as errors)
python -W error -m unittest discover -v
PowerShellpython data_profiler.py data/raw/messy_ecommerce_sales.csv -o profile_report.txt
python data_cleaner.py data/raw/messy_ecommerce_sales.csv -o cleaned_only.csv
python outlier_handler.py cleaned_only.csv --bound Revenue=0: -o sanitized_only.csv
python eda_engine.py sanitized_only.csv -o eda_outputs

🚧 9. Limitations & NotesDataset Scale: The demonstration uses a synthetic 23-row e-commerce CSV tailored to trigger every anomaly class. Larger datasets may warrant tuned IQR multipliers (-k) or custom domain bounds.Winsorization Trade-off: Capping extreme spikes (Revenue: 375000 → 69675) protects summary statistics, but genuine bulk enterprise orders should be preserved in a separate flag column for revenue-total reporting.Linear Correlation Only: Pearson heatmaps measure linear association and do not capture non-linear relationships or causation.Date Imputation: Median-date imputation maintains zero nulls for downstream pipelines; time-series forecasting workflows should consider dropping or flagging imputed rows instead.

👤 Author Md Zahid BCA Final-Year Student  |  Data Science & Software DevelopmentBuilt with Python, pandas, NumPy, matplotlib & seaborn  ·  Week 1 Milestone — 4-Week Data Science Track
