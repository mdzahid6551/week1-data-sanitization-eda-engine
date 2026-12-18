"""Unified end-to-end data profiling, cleaning, outlier mitigation, and EDA pipeline.

Wires together the four modular stages via the ``DataSanitizationEngine`` facade
without duplicating any underlying logic:
    1. ``data_profiler``  -> Raw ``DatasetProfile`` before mutations.
    2. ``data_cleaner``   -> Pure normalization, date parsing, deduplication, imputation.
    3. ``outlier_handler``-> Domain-bound clipping followed by Tukey IQR Winsorization.
    4. ``data_profiler``  -> Post-sanitization ``DatasetProfile`` verifying 0 nulls,
                             0 duplicates, and bounded numeric ranges before CSV export.
    5. ``eda_engine``     -> Headless 300-DPI charts and structured business insights.

Usage (CLI):
    python pipeline.py your_dataset.csv -o cleaned_data.csv --figures-dir eda_outputs
    python pipeline.py raw.csv --bound price=0: --bound age=0:120 --exclude-outlier-col id

Usage (Library):
    from pipeline import DataSanitizationEngine, PipelineConfig

    config = PipelineConfig(
        raw_csv_path="your_dataset.csv",
        cleaned_csv_path="cleaned_data.csv",
        figures_dir="eda_outputs",
        report_output_path="sanitization_audit_report.md",
        domain_bounds={"price": (0, None), "customer_age": (0, 120)},
    )
    result = DataSanitizationEngine(config).run()
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Literal

import pandas as pd

from data_cleaner import (
    CaseStrategy,
    CleaningReport,
    DateMissingStrategy,
    clean_data,
    format_cleaning_report,
    parse_derived_product_spec,
)
from data_profiler import (
    DEFAULT_DATASET_PATH,
    DatasetProfile,
    format_profile_report,
    load_dataset,
    profile_dataframe,
)
from eda_engine import (
    DEFAULT_DPI,
    DEFAULT_OUTPUT_DIR,
    EDAReport,
    format_eda_report,
    run_eda,
)
from outlier_handler import (
    DEFAULT_IQR_MULTIPLIER,
    BoundSpec,
    OutlierReport,
    format_outlier_report,
    handle_outliers,
    parse_bound_spec,
)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration controlling paths and parameters across all pipeline stages."""

    raw_csv_path: Path | str = DEFAULT_DATASET_PATH
    cleaned_csv_path: Path | str = Path("cleaned_data.csv")
    figures_dir: Path | str = DEFAULT_OUTPUT_DIR
    report_output_path: Path | str | None = Path("sanitization_audit_report.md")
    sep: str = ","
    encoding: str | None = None
    date_columns: Sequence[str] | None = None
    auto_parse_dates: bool = True
    case_strategy: CaseStrategy = "canonical"
    column_case_strategies: Mapping[str, CaseStrategy] | None = None
    date_missing_strategy: DateMissingStrategy = "median"
    derived_products: Mapping[str, tuple[str, str]] | None = None
    auto_derive_products: bool = True
    domain_bounds: Mapping[str, BoundSpec] | None = None
    ignore_missing_bound_columns: bool = False
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER
    exclude_outlier_cols: Sequence[str] | None = None
    apply_iqr: bool = True
    metric_col: str | None = None
    category_col: str | None = None
    agg: Literal["sum", "mean"] = "sum"
    exclude_correlation_cols: Sequence[str] | None = None
    dpi: int = DEFAULT_DPI


@dataclass(frozen=True)
class PipelineResult:
    """Frozen audit container capturing all stage reports and exported artifact paths."""

    raw_profile: DatasetProfile
    cleaning_report: CleaningReport
    outlier_report: OutlierReport
    sanitized_profile: DatasetProfile
    eda_report: EDAReport
    sanitized_df: pd.DataFrame
    cleaned_csv_path: Path
    report_output_path: Path | None
    generated_plots: tuple[Path, ...]
    combined_report: str


def _format_num(value: float | int | object) -> str:
    """Format numeric summary scalars cleanly for Markdown comparison tables."""
    if value is None or pd.isna(value):
        return "N/A"
    fval = float(value)
    if not math.isfinite(fval):
        return str(fval)
    return f"{fval:,.4f}".rstrip("0").rstrip(".")


def _build_before_after_comparison(
    raw_profile: DatasetProfile,
    sanitized_profile: DatasetProfile,
) -> str:
    """Build Markdown tables comparing raw vs post-sanitization dataset profiles."""
    raw_rows, raw_cols = raw_profile.shape
    clean_rows, clean_cols = sanitized_profile.shape
    raw_missing_pct = (
        (raw_profile.total_missing_cells / raw_profile.total_cells) * 100.0
        if raw_profile.total_cells > 0
        else 0.0
    )
    clean_missing_pct = (
        (sanitized_profile.total_missing_cells / sanitized_profile.total_cells) * 100.0
        if sanitized_profile.total_cells > 0
        else 0.0
    )

    lines = [
        "### Dataset Health Comparison (Before vs. After)",
        "",
        "| Metric | Before (Raw) | After (Sanitized) |",
        "| --- | ---: | ---: |",
        f"| Rows | {raw_rows:,} | {clean_rows:,} |",
        f"| Columns | {raw_cols:,} | {clean_cols:,} |",
        f"| Total Missing Cells | {raw_profile.total_missing_cells:,} ({raw_missing_pct:.2f}%) | "
        f"{sanitized_profile.total_missing_cells:,} ({clean_missing_pct:.2f}%) |",
        f"| Exact Duplicate Rows | {raw_profile.duplicate_rows:,} | {sanitized_profile.duplicate_rows:,} |",
    ]

    raw_num = raw_profile.numeric_summary
    clean_num = sanitized_profile.numeric_summary
    num_cols: list[str] = []
    if raw_num is not None:
        num_cols.extend(list(raw_num.columns))
    if clean_num is not None:
        for col in clean_num.columns:
            if col not in num_cols:
                num_cols.append(col)

    if num_cols:
        lines.extend(
            [
                "",
                "### Numeric Range Comparison (Min / Max)",
                "",
                "| Column | Before Min | Before Max | After Min | After Max |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for col in num_cols:
            b_min = _format_num(raw_num.loc["min", col]) if (raw_num is not None and col in raw_num.columns) else "N/A"
            b_max = _format_num(raw_num.loc["max", col]) if (raw_num is not None and col in raw_num.columns) else "N/A"
            a_min = _format_num(clean_num.loc["min", col]) if (clean_num is not None and col in clean_num.columns) else "N/A"
            a_max = _format_num(clean_num.loc["max", col]) if (clean_num is not None and col in clean_num.columns) else "N/A"
            lines.append(f"| `{col}` | {b_min} | {b_max} | {a_min} | {a_max} |")

    return "\n".join(lines)


def format_combined_audit_report(
    *,
    raw_profile: DatasetProfile,
    cleaning_report: CleaningReport,
    outlier_report: OutlierReport,
    sanitized_profile: DatasetProfile,
    eda_report: EDAReport,
    cleaned_csv_path: Path,
    report_output_path: Path | None,
) -> str:
    """Assemble the consolidated Markdown audit report across all pipeline stages."""
    comparison_md = _build_before_after_comparison(raw_profile, sanitized_profile)
    artifacts_lines = [f"- **Sanitized CSV**: `{cleaned_csv_path}`"]
    if report_output_path is not None:
        artifacts_lines.append(f"- **Audit Report**: `{report_output_path}`")
    for plot_path in eda_report.generated_plots:
        artifacts_lines.append(f"- **EDA Chart (300 DPI)**: `{plot_path}`")

    insights_md = (
        "\n".join(f"- {item}" for item in eda_report.insights)
        if eda_report.insights
        else "- No EDA insights generated."
    )

    sections = [
        f"# Data Sanitization & EDA Audit Report\n\n**Source Dataset**: `{raw_profile.dataset_name}`",
        comparison_md,
        "### Exported Artifacts\n\n" + "\n".join(artifacts_lines),
        "### Key EDA Business Insights\n\n" + insights_md,
        "## Stage 1: Raw Data Profile (Before)\n\n```text\n"
        + format_profile_report(raw_profile)
        + "\n```",
        "## Stage 2: Data Cleaning Audit\n\n```text\n"
        + format_cleaning_report(cleaning_report)
        + "\n```",
        "## Stage 3: Outlier Mitigation Audit\n\n```text\n"
        + format_outlier_report(outlier_report)
        + "\n```",
        "## Stage 4: Post-Sanitization Data Profile (After)\n\n```text\n"
        + format_profile_report(sanitized_profile)
        + "\n```",
        "## Stage 5: Automated EDA Summary\n\n```text\n"
        + format_eda_report(eda_report)
        + "\n```",
    ]
    return "\n\n".join(sections)


class DataSanitizationEngine:
    """Facade orchestrating profiling, cleaning, outlier mitigation, export, and EDA."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def run_on_dataframe(
        self,
        raw_df: pd.DataFrame,
        *,
        dataset_name: str | None = None,
    ) -> PipelineResult:
        """Execute the full pipeline on an in-memory DataFrame without mutating it."""
        cfg = self.config
        source_name = dataset_name or str(Path(cfg.raw_csv_path))
        cleaned_csv_path = Path(cfg.cleaned_csv_path)
        figures_dir = Path(cfg.figures_dir)
        report_output_path = (
            Path(cfg.report_output_path) if cfg.report_output_path is not None else None
        )

        # Stage 1: Profile raw input before any transformations
        raw_profile = profile_dataframe(raw_df, dataset_name=source_name)

        # Stage 2: Pure cleaning (placeholders, dates, case, dedup, derived products, imputation)
        cleaned_df, cleaning_report = clean_data(
            raw_df,
            dataset_name=source_name,
            date_columns=cfg.date_columns,
            auto_parse_dates=cfg.auto_parse_dates,
            case_strategy=cfg.case_strategy,
            column_case_strategies=cfg.column_case_strategies,
            date_missing_strategy=cfg.date_missing_strategy,
            derived_products=cfg.derived_products,
            auto_derive_products=cfg.auto_derive_products,
        )

        # Stage 3: Two-layer outlier mitigation (domain bounds -> Tukey IQR Winsorization)
        sanitized_df, outlier_report = handle_outliers(
            cleaned_df,
            domain_bounds=cfg.domain_bounds,
            ignore_missing_bound_columns=cfg.ignore_missing_bound_columns,
            k=cfg.iqr_multiplier,
            exclude_iqr_columns=cfg.exclude_outlier_cols,
            apply_iqr=cfg.apply_iqr,
            dataset_name=source_name,
        )

        # Stage 4: Profile sanitized DataFrame before exporting
        sanitized_profile = profile_dataframe(
            sanitized_df,
            dataset_name=str(cleaned_csv_path),
        )

        cleaned_csv_path.parent.mkdir(parents=True, exist_ok=True)
        sanitized_df.to_csv(cleaned_csv_path, index=False, encoding="utf-8")

        # Stage 5: Automated headless EDA on sanitized data
        eda_report = run_eda(
            sanitized_df,
            output_dir=figures_dir,
            dataset_name=str(cleaned_csv_path),
            metric=cfg.metric_col,
            category=cfg.category_col,
            agg=cfg.agg,
            exclude_correlation_columns=cfg.exclude_correlation_cols,
            dpi=cfg.dpi,
        )

        combined_report = format_combined_audit_report(
            raw_profile=raw_profile,
            cleaning_report=cleaning_report,
            outlier_report=outlier_report,
            sanitized_profile=sanitized_profile,
            eda_report=eda_report,
            cleaned_csv_path=cleaned_csv_path,
            report_output_path=report_output_path,
        )

        if report_output_path is not None:
            report_output_path.parent.mkdir(parents=True, exist_ok=True)
            report_output_path.write_text(combined_report + "\n", encoding="utf-8")

        return PipelineResult(
            raw_profile=raw_profile,
            cleaning_report=cleaning_report,
            outlier_report=outlier_report,
            sanitized_profile=sanitized_profile,
            eda_report=eda_report,
            sanitized_df=sanitized_df,
            cleaned_csv_path=cleaned_csv_path,
            report_output_path=report_output_path,
            generated_plots=eda_report.generated_plots,
            combined_report=combined_report,
        )

    def run(self) -> PipelineResult:
        """Load ``config.raw_csv_path`` and execute the end-to-end pipeline."""
        cfg = self.config
        raw_path = Path(cfg.raw_csv_path)
        raw_df = load_dataset(raw_path, sep=cfg.sep, encoding=cfg.encoding)
        return self.run_on_dataframe(raw_df, dataset_name=str(raw_path))


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the unified sanitization pipeline."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end data profiling, cleaning, outlier mitigation, and EDA."
    )
    parser.add_argument(
        "raw_csv_path",
        nargs="?",
        default=str(DEFAULT_DATASET_PATH),
        help=f"Path to the raw input CSV file (default: {DEFAULT_DATASET_PATH}).",
    )
    parser.add_argument(
        "-o",
        "--cleaned-csv",
        type=Path,
        default=Path("cleaned_data.csv"),
        help="Destination path for the sanitized CSV (default: cleaned_data.csv).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for 300-DPI PNG charts (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("sanitization_audit_report.md"),
        help="Destination path for the combined audit report (default: sanitization_audit_report.md).",
    )
    parser.add_argument(
        "--no-report-file",
        action="store_true",
        help="Print the combined audit report to stdout without writing a report file.",
    )
    parser.add_argument("--sep", default=",", help="CSV delimiter (default: ',').")
    parser.add_argument("--encoding", default=None, help="Optional CSV file encoding.")
    parser.add_argument(
        "--date-col",
        dest="date_columns",
        action="append",
        default=None,
        help="Explicit column name to parse as datetime (repeatable).",
    )
    parser.add_argument(
        "--no-auto-dates",
        action="store_true",
        help="Disable automatic detection of date-like string columns.",
    )
    parser.add_argument(
        "--case-strategy",
        choices=("none", "canonical", "title", "lower", "upper"),
        default="canonical",
        help="String casing normalization strategy (default: canonical).",
    )
    parser.add_argument(
        "--date-missing-strategy",
        choices=("none", "drop", "median", "mode", "ffill", "bfill"),
        default="median",
        help="Strategy for coerced/missing NaT date values (default: median).",
    )
    parser.add_argument(
        "--derive-product",
        dest="derived_products",
        action="append",
        type=parse_derived_product_spec,
        default=None,
        help="Derive missing target values via 'Target=ColA*ColB'. Repeatable.",
    )
    parser.add_argument(
        "--no-auto-derive",
        action="store_true",
        help="Disable automatic inference of verified qty * unit_price product columns.",
    )
    parser.add_argument(
        "--bound",
        dest="bounds",
        action="append",
        type=parse_bound_spec,
        default=[],
        help="Domain bound in 'column=min:max' format (repeatable).",
    )
    parser.add_argument(
        "-k",
        "--iqr-multiplier",
        type=float,
        default=DEFAULT_IQR_MULTIPLIER,
        help=f"Tukey IQR fence multiplier (default: {DEFAULT_IQR_MULTIPLIER}).",
    )
    parser.add_argument(
        "--exclude-outlier-col",
        dest="exclude_outlier_cols",
        action="append",
        default=None,
        help="Numeric column to exclude from IQR Winsorization (repeatable).",
    )
    parser.add_argument(
        "--no-iqr",
        action="store_true",
        help="Disable Tukey IQR Winsorization.",
    )
    parser.add_argument("--metric", default=None, help="Explicit primary numeric metric for EDA.")
    parser.add_argument("--category", default=None, help="Explicit categorical column for EDA.")
    parser.add_argument(
        "--agg",
        choices=("sum", "mean"),
        default="sum",
        help="Aggregation for categorical EDA bar plot (default: sum).",
    )
    parser.add_argument(
        "--exclude-corr",
        dest="exclude_corr",
        action="append",
        default=None,
        help="Numeric column to exclude from correlation heatmap (repeatable).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help=f"PNG resolution in DPI (default: {DEFAULT_DPI}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the unified data sanitization and EDA pipeline."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config = PipelineConfig(
        raw_csv_path=args.raw_csv_path,
        cleaned_csv_path=args.cleaned_csv,
        figures_dir=args.figures_dir,
        report_output_path=None if args.no_report_file else args.report_output,
        sep=args.sep,
        encoding=args.encoding,
        date_columns=args.date_columns,
        auto_parse_dates=not args.no_auto_dates,
        case_strategy=args.case_strategy,
        date_missing_strategy=args.date_missing_strategy,
        derived_products=dict(args.derived_products) if args.derived_products else None,
        auto_derive_products=not args.no_auto_derive,
        domain_bounds=dict(args.bounds) or None,
        iqr_multiplier=args.iqr_multiplier,
        exclude_outlier_cols=args.exclude_outlier_cols,
        apply_iqr=not args.no_iqr,
        metric_col=args.metric,
        category_col=args.category,
        agg=args.agg,
        exclude_correlation_cols=args.exclude_corr,
        dpi=args.dpi,
    )

    try:
        result = DataSanitizationEngine(config).run()
    except (FileNotFoundError, ValueError, OSError, UnicodeDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(result.combined_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
