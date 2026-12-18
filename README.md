# Modular Data Profiling, Cleaning, Outlier Mitigation & EDA Pipeline

A modular, pandas 3.0+-safe Python toolkit for profiling, cleaning, mitigating outliers, and generating headless exploratory charts and audit reports for CSV datasets.

## Architecture Overview

```
raw_csv ──▶ [data_profiler] ──▶ [data_cleaner] ──▶ [outlier_handler] ──▶ [data_profiler] ──▶ [eda_engine]
             (Before Profile)    (Pure Copy)        (Domain -> IQR)      (After Profile)     (3x 300-DPI PNG)
                                                                                │
                                                                                ▼
                                                                    cleaned_data.csv + audit_report.md
```

### Modules

| Module | Responsibility |
| --- | --- |
| `data_profiler.py` | Loads CSV files (`load_dataset`), captures shape, `df.info()`, per-column missing counts/percentages, exact duplicate counts, and `df.describe()` summaries (`DatasetProfile`). |
| `data_cleaner.py` | Pure DataFrame cleaning (`clean_data`): copies inputs, normalizes placeholder strings (`"nan"`, `"none"`, `"null"`, `""`) to `pd.NA`, parses dates (`format="mixed"`), drops exact duplicates, and imputes numeric medians (promoting `Int64` to `Float64` when fractional) and categorical modes (`CleaningReport`). |
| `outlier_handler.py` | Two-layer pure mitigation (`handle_outliers`): clips hard domain bounds first (`clip_domain_bounds`), then applies Tukey IQR Winsorization (`cap_iqr_outliers`, skipping binary `{0, 1}` and zero-IQR columns, and promoting `Int64` to `Float64` on fractional bounds) (`OutlierReport`). |
| `eda_engine.py` | Headless (`Agg`) `matplotlib` chart generation (`run_eda`): histogram + pure-NumPy Gaussian KDE + mean/median lines (`distribution.png`), categorical bar breakdown (`categorical_breakdown.png`), and Pearson correlation heatmap (`correlation_heatmap.png`) at 300 DPI with deterministic insights (`EDAReport`). |
| `pipeline.py` | Unified `DataSanitizationEngine` facade wired via `PipelineConfig` and returning `PipelineResult` with Before/After profiling comparison tables, exported `cleaned_data.csv`, 3 PNG charts, and a combined Markdown audit report. |

## Quickstart

### 1. Run the Unified Pipeline (CLI)

```powershell
python pipeline.py your_dataset.csv `
  -o cleaned_data.csv `
  --figures-dir eda_outputs `
  --report-output sanitization_audit_report.md `
  --bound price=0: `
  --bound customer_age=0:120 `
  --exclude-outlier-col order_id
```

### 2. Run Programmatically (Python)

```python
from pipeline import DataSanitizationEngine, PipelineConfig

config = PipelineConfig(
    raw_csv_path="your_dataset.csv",
    cleaned_csv_path="cleaned_data.csv",
    figures_dir="eda_outputs",
    report_output_path="sanitization_audit_report.md",
    domain_bounds={"price": (0, None), "customer_age": (0, 120)},
    exclude_outlier_cols=["order_id"],
)

result = DataSanitizationEngine(config).run()
print(result.combined_report)
```

### 3. Run Individual Stage CLIs

```powershell
python data_profiler.py your_dataset.csv -o profile_report.txt
python data_cleaner.py your_dataset.csv -o cleaned.csv --report-output cleaning_report.txt
python outlier_handler.py cleaned.csv --bound price=0: -o sanitized.csv --report-output outlier_report.txt
python eda_engine.py sanitized.csv -o eda_outputs --metric price --category segment --agg sum
```

## Running Tests

All modules are verified under `python -W error` (warnings treated as errors) for pandas 3.0+ Copy-on-Write and headless `matplotlib` safety:

```powershell
python -W error -m unittest discover -v
```
