"""Modular two-layer numeric outlier handling for cleaned pandas DataFrames.

Designed to run after ``clean_data()`` in ``data_cleaner.py`` while remaining pure
(operating on a copy of the input DataFrame) and warning-free under pandas 3.0+:
    1. Domain / Structural Anomalies (``clip_domain_bounds``): Enforce hard physical
       or business bounds (e.g. ``price >= 0``, ``0 <= customer_age <= 120``) *before*
       quantile computation so corrupted sentinels (e.g. ``-999``, ``999999``) do not
       distort ``Q1``, ``Q3``, or ``IQR``.
    2. Statistical Outliers (``cap_iqr_outliers``): Apply Tukey-fence Winsorization
       (``[Q1 - k * IQR, Q3 + k * IQR]``, default ``k=1.5``), skipping binary/boolean-like
       numeric columns and columns with ``IQR == 0``.
    3. Nullable Integer Safety: Automatically promote nullable integer columns
       (e.g. ``Int64``) to ``Float64`` whenever a fractional bound or fence is applied
       so pandas 3.0+ never raises ``TypeError``.

Usage (CLI):
    python outlier_handler.py cleaned_dataset.csv --bound price=0: --bound customer_age=0:120 -o final.csv

Usage (Library):
    from outlier_handler import format_outlier_report, handle_outliers

    final_df, report = handle_outliers(
        cleaned_df,
        domain_bounds={"price": (0, None), "customer_age": (0, 120)},
    )
    print(format_outlier_report(report))
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

import pandas as pd

from data_profiler import DEFAULT_DATASET_PATH, load_dataset

DEFAULT_IQR_MULTIPLIER = 1.5
DEFAULT_SECTION_WIDTH = 80


@dataclass(frozen=True)
class DomainBound:
    """Inclusive lower and/or upper domain constraint for a numeric column."""

    lower: float | int | None = None
    upper: float | int | None = None


BoundSpec = tuple[float | int | None, float | int | None] | DomainBound


@dataclass(frozen=True)
class DomainClipAudit:
    """Audit record for domain-bound clipping applied to a single column."""

    lower_bound: float | None
    upper_bound: float | None
    clipped_low_count: int
    clipped_high_count: int
    cast_to_float: bool = False

    @property
    def total_clipped(self) -> int:
        """Total values clipped at either lower or upper domain bounds."""
        return self.clipped_low_count + self.clipped_high_count


@dataclass(frozen=True)
class IQRCapAudit:
    """Audit record for Tukey-fence IQR Winsorization on a single column."""

    q1: float
    q3: float
    iqr: float
    k: float
    lower_fence: float
    upper_fence: float
    capped_low_count: int
    capped_high_count: int
    cast_to_float: bool = False

    @property
    def total_capped(self) -> int:
        """Total values capped at either the lower or upper Tukey fence."""
        return self.capped_low_count + self.capped_high_count


@dataclass(frozen=True)
class OutlierReport:
    """Structured audit trail capturing domain clipping and IQR Winsorization."""

    dataset_name: str
    shape: tuple[int, int]
    iqr_multiplier: float
    domain_clips: dict[str, DomainClipAudit]
    iqr_caps: dict[str, IQRCapAudit]
    skipped_columns: dict[str, str]

    @property
    def total_domain_clipped(self) -> int:
        """Total cell values clipped across all domain-constrained columns."""
        return sum(audit.total_clipped for audit in self.domain_clips.values())

    @property
    def total_iqr_capped(self) -> int:
        """Total cell values capped across all IQR-winsorized columns."""
        return sum(audit.total_capped for audit in self.iqr_caps.values())


def _unpack_bound(col: str, spec: BoundSpec) -> tuple[float | None, float | None]:
    """Validate and normalize a bound specification into ``(lower, upper)`` floats or ``None``."""
    if isinstance(spec, DomainBound):
        raw_lower, raw_upper = spec.lower, spec.upper
    elif isinstance(spec, tuple) and len(spec) == 2:
        raw_lower, raw_upper = spec
    else:
        raise ValueError(
            f"Invalid domain bound for column '{col}': expected a 2-tuple (lower, upper) or DomainBound."
        )

    lower = float(raw_lower) if raw_lower is not None else None
    upper = float(raw_upper) if raw_upper is not None else None

    if lower is not None and not math.isfinite(lower):
        raise ValueError(f"Lower bound for column '{col}' must be finite, got {raw_lower!r}.")
    if upper is not None and not math.isfinite(upper):
        raise ValueError(f"Upper bound for column '{col}' must be finite, got {raw_upper!r}.")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError(
            f"Invalid domain bounds for column '{col}': lower ({lower}) > upper ({upper})."
        )
    return lower, upper


def _clip_series_safely(
    series: pd.Series,
    *,
    lower: float | None,
    upper: float | None,
) -> tuple[pd.Series, int, int, bool]:
    """Clip a numeric Series without mutating inputs or raising Int64 TypeErrors.

    Returns:
        Tuple of ``(clipped_series, clipped_low_count, clipped_high_count, cast_to_float)``.
    """
    clipped_low = int((series < lower).fillna(False).sum()) if lower is not None else 0
    clipped_high = int((series > upper).fillna(False).sum()) if upper is not None else 0

    if clipped_low == 0 and clipped_high == 0:
        return series, 0, 0, False

    needs_float_low = clipped_low > 0 and lower is not None and not lower.is_integer()
    needs_float_high = clipped_high > 0 and upper is not None and not upper.is_integer()
    needs_float = needs_float_low or needs_float_high

    is_int_dtype = pd.api.types.is_integer_dtype(series.dtype)
    is_nullable_int = is_int_dtype and isinstance(series.dtype, pd.api.extensions.ExtensionDtype)

    working = series
    cast_to_float = False
    if is_int_dtype and needs_float:
        if is_nullable_int:
            working = series.astype("Float64")
        cast_to_float = True

    clipped = working.clip(lower=lower, upper=upper)
    if is_int_dtype and pd.api.types.is_float_dtype(clipped.dtype):
        cast_to_float = True

    return clipped, clipped_low, clipped_high, cast_to_float


def clip_domain_bounds(
    df: pd.DataFrame,
    bounds: Mapping[str, BoundSpec] | None,
    *,
    ignore_missing_columns: bool = False,
) -> tuple[pd.DataFrame, dict[str, DomainClipAudit]]:
    """Clip columns to explicit domain/structural bounds on a copy of ``df``.

    Args:
        df: Input DataFrame (never mutated).
        bounds: Mapping from column name to ``(lower, upper)`` or ``DomainBound``.
            Use ``None`` for either endpoint to leave that side unbounded.
        ignore_missing_columns: If True, skip bounds whose column is absent from ``df``;
            otherwise raise ``ValueError``.

    Returns:
        Tuple of ``(clipped_df, domain_clips_audit)``.

    Raises:
        ValueError: If a bound is invalid, targets a non-numeric column, or names a missing
            column when ``ignore_missing_columns=False``.
    """
    cleaned_df = df.copy()
    audits: dict[str, DomainClipAudit] = {}

    if not bounds:
        return cleaned_df, audits

    for col, spec in bounds.items():
        if col not in cleaned_df.columns:
            if ignore_missing_columns:
                continue
            raise ValueError(f"Domain bound column '{col}' not found in DataFrame.")

        series = cleaned_df[col]
        if not pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(
            series.dtype
        ) or pd.api.types.is_complex_dtype(series.dtype):
            raise ValueError(
                f"Domain bound column '{col}' must have a real numeric dtype, got {series.dtype}."
            )

        lower, upper = _unpack_bound(col, spec)
        if lower is None and upper is None:
            continue

        clipped, low_cnt, high_cnt, cast_to_float = _clip_series_safely(
            series,
            lower=lower,
            upper=upper,
        )
        if low_cnt > 0 or high_cnt > 0:
            cleaned_df[col] = clipped

        audits[col] = DomainClipAudit(
            lower_bound=lower,
            upper_bound=upper,
            clipped_low_count=low_cnt,
            clipped_high_count=high_cnt,
            cast_to_float=cast_to_float,
        )

    return cleaned_df, audits


def is_binary_numeric_series(series: pd.Series) -> bool:
    """Return True if a non-empty numeric Series contains only values in ``{0, 1}``."""
    non_null = series.dropna()
    if non_null.empty:
        return False
    return set(non_null.unique()).issubset({0, 1})


def cap_iqr_outliers(
    df: pd.DataFrame,
    *,
    k: float = DEFAULT_IQR_MULTIPLIER,
    columns: Sequence[str] | None = None,
    exclude_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, IQRCapAudit], dict[str, str]]:
    """Winsorize numeric outliers using Tukey fences ``[Q1 - k * IQR, Q3 + k * IQR]``.

    Skips binary/boolean-like numeric columns (values subset of ``{0, 1}``),
    columns with ``IQR == 0``, all-missing columns, and explicitly excluded columns.

    Args:
        df: Input DataFrame (never mutated).
        k: Tukey fence multiplier (default ``1.5``). Must be non-negative.
        columns: Optional subset of numeric columns to evaluate (defaults to all numeric).
        exclude_columns: Optional column names to skip (e.g., identifier columns).

    Returns:
        Tuple of ``(winsorized_df, iqr_caps_audit, skipped_columns_reasons)``.

    Raises:
        ValueError: If ``k < 0`` or any explicitly specified column is missing/non-numeric.
    """
    if k < 0 or not math.isfinite(k):
        raise ValueError(f"IQR multiplier 'k' must be finite and >= 0, got {k!r}.")

    cleaned_df = df.copy()
    audits: dict[str, IQRCapAudit] = {}
    skipped: dict[str, str] = {}
    excluded_set = set(exclude_columns or ())

    if columns is not None:
        target_cols = list(dict.fromkeys(columns))
        missing = [col for col in target_cols if col not in cleaned_df.columns]
        if missing:
            raise ValueError(f"Requested IQR columns not found in DataFrame: {missing}")
        for col in target_cols:
            dtype = cleaned_df[col].dtype
            if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
                raise ValueError(
                    f"Requested IQR column '{col}' must be numeric, got {dtype}."
                )
    else:
        target_cols = list(cleaned_df.select_dtypes(include=["number"]).columns)

    for col in target_cols:
        if col in excluded_set:
            skipped[col] = "excluded"
            continue

        series = cleaned_df[col]
        if pd.api.types.is_complex_dtype(series.dtype):
            skipped[col] = "complex_dtype"
            continue

        non_null = series.dropna()
        if non_null.empty:
            skipped[col] = "all_missing"
            continue

        if is_binary_numeric_series(series):
            skipped[col] = "binary_or_boolean_like"
            continue

        q1 = float(non_null.quantile(0.25))
        q3 = float(non_null.quantile(0.75))
        iqr = q3 - q1

        if not (math.isfinite(q1) and math.isfinite(q3) and math.isfinite(iqr)):
            skipped[col] = "non_finite_quantiles"
            continue

        if iqr <= 0.0:
            skipped[col] = "zero_iqr"
            continue

        lower_fence = q1 - k * iqr
        upper_fence = q3 + k * iqr

        capped, low_cnt, high_cnt, cast_to_float = _clip_series_safely(
            series,
            lower=lower_fence,
            upper=upper_fence,
        )
        if low_cnt > 0 or high_cnt > 0:
            cleaned_df[col] = capped

        audits[col] = IQRCapAudit(
            q1=q1,
            q3=q3,
            iqr=iqr,
            k=k,
            lower_fence=lower_fence,
            upper_fence=upper_fence,
            capped_low_count=low_cnt,
            capped_high_count=high_cnt,
            cast_to_float=cast_to_float,
        )

    return cleaned_df, audits, skipped


def handle_outliers(
    df: pd.DataFrame,
    *,
    domain_bounds: Mapping[str, BoundSpec] | None = None,
    ignore_missing_bound_columns: bool = False,
    k: float = DEFAULT_IQR_MULTIPLIER,
    iqr_columns: Sequence[str] | None = None,
    exclude_iqr_columns: Sequence[str] | None = None,
    apply_iqr: bool = True,
    dataset_name: str = "<DataFrame>",
) -> tuple[pd.DataFrame, OutlierReport]:
    """Run two-layer pure outlier mitigation on a DataFrame copy.

    Stage 1 applies hard ``domain_bounds`` via ``clip_domain_bounds`` so corrupted
    sentinel values do not skew quantile calculations. Stage 2 applies Tukey-fence
    Winsorization via ``cap_iqr_outliers`` (unless ``apply_iqr=False``).
    """
    working_df = df.copy()

    working_df, domain_clips = clip_domain_bounds(
        working_df,
        domain_bounds,
        ignore_missing_columns=ignore_missing_bound_columns,
    )

    if apply_iqr:
        working_df, iqr_caps, skipped_columns = cap_iqr_outliers(
            working_df,
            k=k,
            columns=iqr_columns,
            exclude_columns=exclude_iqr_columns,
        )
    else:
        iqr_caps = {}
        skipped_columns = {}

    report = OutlierReport(
        dataset_name=dataset_name,
        shape=working_df.shape,
        iqr_multiplier=k,
        domain_clips=domain_clips,
        iqr_caps=iqr_caps,
        skipped_columns=skipped_columns,
    )
    return working_df, report


def handle_outliers_csv(
    file_path: str | Path,
    *,
    sep: str = ",",
    encoding: str | None = None,
    output_csv_path: str | Path | None = None,
    **outlier_kwargs: Any,
) -> tuple[pd.DataFrame, OutlierReport]:
    """Load a CSV file, apply ``handle_outliers``, and optionally save the output CSV."""
    df = load_dataset(file_path, sep=sep, encoding=encoding)
    result_df, report = handle_outliers(
        df,
        dataset_name=str(Path(file_path)),
        **outlier_kwargs,
    )

    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(out_path, index=False, encoding="utf-8")

    return result_df, report


def _format_section(title: str, body: str, *, width: int = DEFAULT_SECTION_WIDTH) -> str:
    """Format a report section with a consistent header and underline."""
    return f"{title}\n{'-' * width}\n{body}"


def format_outlier_report(
    report: OutlierReport,
    *,
    width: int = DEFAULT_SECTION_WIDTH,
) -> str:
    """Render an ``OutlierReport`` into a readable multi-section audit summary."""
    banner = "=" * width
    header = (
        f"{banner}\n"
        f"OUTLIER HANDLING AUDIT REPORT\n"
        f"Dataset: {report.dataset_name}\n"
        f"{banner}"
    )

    rows, cols = report.shape
    overview_body = (
        f"Shape                    : ({rows:,}, {cols:,})\n"
        f"IQR multiplier (k)       : {report.iqr_multiplier:g}\n"
        f"Domain values clipped    : {report.total_domain_clipped:,}\n"
        f"IQR outliers capped      : {report.total_iqr_capped:,}"
    )

    if report.domain_clips:
        domain_lines = []
        for col, audit in report.domain_clips.items():
            low_str = f"{audit.lower_bound:g}" if audit.lower_bound is not None else "-inf"
            high_str = f"{audit.upper_bound:g}" if audit.upper_bound is not None else "+inf"
            cast_note = " [cast Int -> Float64]" if audit.cast_to_float else ""
            domain_lines.append(
                f"  - {col} [{low_str}, {high_str}]: clipped {audit.total_clipped:,} "
                f"(low={audit.clipped_low_count:,}, high={audit.clipped_high_count:,}){cast_note}"
            )
        domain_body = "\n".join(domain_lines)
    else:
        domain_body = "No domain bounds configured."

    if report.iqr_caps:
        iqr_lines = []
        for col, audit in report.iqr_caps.items():
            cast_note = " [cast Int -> Float64]" if audit.cast_to_float else ""
            iqr_lines.append(
                f"  - {col}: Q1={audit.q1:g}, Q3={audit.q3:g}, IQR={audit.iqr:g}, "
                f"fences=[{audit.lower_fence:g}, {audit.upper_fence:g}], "
                f"capped={audit.total_capped:,} (low={audit.capped_low_count:,}, "
                f"high={audit.capped_high_count:,}){cast_note}"
            )
        iqr_body = "\n".join(iqr_lines)
    else:
        iqr_body = "No columns processed for IQR Winsorization."

    sections = [
        header,
        _format_section("1. Outlier Handling Overview", overview_body, width=width),
        _format_section("2. Domain / Structural Bounds", domain_body, width=width),
        _format_section("3. Statistical Outliers (IQR Winsorization)", iqr_body, width=width),
    ]

    if report.skipped_columns:
        skipped_body = "\n".join(
            f"  - {col}: skipped ({reason})"
            for col, reason in report.skipped_columns.items()
        )
        sections.append(_format_section("4. Skipped Numeric Columns", skipped_body, width=width))

    return "\n\n".join(sections)


def parse_bound_spec(spec: str) -> tuple[str, DomainBound]:
    """Parse a CLI ``col=min:max`` bound specification into ``(column, DomainBound)``."""
    if "=" not in spec or ":" not in spec.split("=", 1)[1]:
        raise argparse.ArgumentTypeError(
            f"Invalid --bound '{spec}'. Expected format 'column=min:max' (leave min or max blank for unbounded)."
        )
    col, range_part = spec.split("=", 1)
    col = col.strip()
    if not col:
        raise argparse.ArgumentTypeError(f"Column name cannot be empty in --bound '{spec}'.")

    low_str, high_str = range_part.split(":", 1)
    try:
        lower = float(low_str.strip()) if low_str.strip() else None
        upper = float(high_str.strip()) if high_str.strip() else None
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Non-numeric bound value in '{spec}': {exc}"
        ) from exc

    return col, DomainBound(lower=lower, upper=upper)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for outlier handling."""
    parser = argparse.ArgumentParser(
        description="Apply domain-bound clipping and Tukey IQR Winsorization to a CSV dataset."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(DEFAULT_DATASET_PATH),
        help=f"Path to the input CSV file (default: {DEFAULT_DATASET_PATH}).",
    )
    parser.add_argument(
        "--sep",
        default=",",
        help="Column delimiter passed to pandas.read_csv (default: ',').",
    )
    parser.add_argument(
        "--encoding",
        default=None,
        help="Optional file encoding passed to pandas.read_csv.",
    )
    parser.add_argument(
        "--bound",
        dest="bounds",
        action="append",
        type=parse_bound_spec,
        default=[],
        help="Domain constraint in 'column=min:max' format (e.g., 'price=0:', 'age=0:120'). Repeatable.",
    )
    parser.add_argument(
        "-k",
        "--iqr-multiplier",
        type=float,
        default=DEFAULT_IQR_MULTIPLIER,
        help=f"Tukey fence multiplier k (default: {DEFAULT_IQR_MULTIPLIER}).",
    )
    parser.add_argument(
        "--exclude-col",
        dest="exclude_columns",
        action="append",
        default=None,
        help="Numeric column name to exclude from IQR Winsorization (repeatable).",
    )
    parser.add_argument(
        "--no-iqr",
        action="store_true",
        help="Skip IQR Winsorization and apply only domain bounds.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output path to save the processed CSV file (UTF-8).",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Optional output path to save the outlier audit report (UTF-8).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for outlier handling."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    domain_bounds = dict(args.bounds)

    try:
        _, report = handle_outliers_csv(
            args.csv_path,
            sep=args.sep,
            encoding=args.encoding,
            output_csv_path=args.output,
            domain_bounds=domain_bounds or None,
            k=args.iqr_multiplier,
            exclude_iqr_columns=args.exclude_columns,
            apply_iqr=not args.no_iqr,
        )
        formatted_report = format_outlier_report(report)
    except (FileNotFoundError, ValueError, OSError, UnicodeDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(formatted_report)

    if args.report_output is not None:
        try:
            args.report_output.parent.mkdir(parents=True, exist_ok=True)
            args.report_output.write_text(formatted_report + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Error writing report to '{args.report_output}': {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
