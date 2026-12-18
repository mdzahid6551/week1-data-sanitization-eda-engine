"""Modular initial data profiling script for CSV datasets using pandas.

Usage (CLI):
    python data_profiler.py path/to/your_dataset.csv
    python data_profiler.py                      # defaults to ./your_dataset.csv
    python data_profiler.py data.tsv --sep "\t" -o report.txt

Usage (Library):
    from data_profiler import format_profile_report, profile_csv

    profile = profile_csv("your_dataset.csv")
    print(format_profile_report(profile))
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import io
from pathlib import Path
import sys
from typing import Any

import pandas as pd

DEFAULT_DATASET_PATH = Path("your_dataset.csv")
DEFAULT_SECTION_WIDTH = 80
DEFAULT_TABLE_LINE_WIDTH = 120
DEFAULT_MAX_COLWIDTH = 40

# Exclude numeric and temporal types when isolating categorical/text/boolean columns.
# Using `exclude` avoids pandas 3.0+ deprecation warnings triggered by `include=['object']`
# while supporting both pandas 2.x and 3.x string, categorical, object, and boolean dtypes.
_NON_CATEGORICAL_DTYPES: tuple[str, ...] = (
    "number",
    "datetime",
    "datetimetz",
    "timedelta",
)

_MISSING_SUMMARY_COLUMNS: tuple[str, ...] = (
    "dtype",
    "non_null_count",
    "missing_count",
    "missing_pct",
)


@dataclass(frozen=True)
class DatasetProfile:
    """Structured container holding initial profiling metrics for a DataFrame."""

    dataset_name: str
    shape: tuple[int, int]
    info_text: str
    missing_summary: pd.DataFrame
    total_missing_cells: int
    total_cells: int
    duplicate_rows: int
    numeric_summary: pd.DataFrame | None
    categorical_summary: pd.DataFrame | None
    datetime_summary: pd.DataFrame | None


def load_dataset(
    file_path: str | Path,
    *,
    sep: str = ",",
    encoding: str | None = None,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load a CSV dataset into a pandas DataFrame with validation.

    Args:
        file_path: Path to the CSV file.
        sep: Field delimiter passed to ``pandas.read_csv``.
        encoding: Optional file encoding passed to ``pandas.read_csv``.
        **read_csv_kwargs: Additional keyword arguments forwarded to ``pandas.read_csv``.

    Returns:
        Loaded pandas DataFrame.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If ``file_path`` is not a file, is empty, or fails CSV parsing.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: '{path}'. "
            "Pass a valid CSV path as an argument or place 'your_dataset.csv' in the working directory."
        )
    if not path.is_file():
        raise ValueError(f"Expected a CSV file path, but got: '{path}'.")

    try:
        return pd.read_csv(path, sep=sep, encoding=encoding, **read_csv_kwargs)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is empty (no columns to parse): '{path}'.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse CSV file '{path}': {exc}") from exc


def capture_dataframe_info(
    df: pd.DataFrame,
    *,
    verbose: bool = True,
    show_counts: bool = True,
    memory_usage: bool | str = True,
) -> str:
    """Capture ``df.info()`` output into a clean string."""
    buffer = io.StringIO()
    df.info(
        buf=buffer,
        verbose=verbose,
        show_counts=show_counts,
        memory_usage=memory_usage,
    )
    return buffer.getvalue().strip()


def summarize_missing_values(
    df: pd.DataFrame,
    *,
    sort_descending: bool = True,
) -> pd.DataFrame:
    """Compute per-column non-null counts, missing counts, and missing percentages.

    Args:
        df: Input DataFrame to inspect.
        sort_descending: If True, sort columns by missing count descending (stable).

    Returns:
        DataFrame indexed by column name with columns ``dtype``, ``non_null_count``,
        ``missing_count``, and ``missing_pct``.
    """
    if df.shape[1] == 0:
        empty = pd.DataFrame(columns=list(_MISSING_SUMMARY_COLUMNS))
        empty.index.name = "column"
        return empty

    total_rows = len(df)
    missing_counts = df.isna().sum()
    non_null_counts = total_rows - missing_counts
    if total_rows > 0:
        missing_pct = (missing_counts / total_rows) * 100.0
    else:
        missing_pct = pd.Series(0.0, index=df.columns, dtype="float64")

    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_null_count": non_null_counts.astype("int64"),
            "missing_count": missing_counts.astype("int64"),
            "missing_pct": missing_pct.astype("float64"),
        },
        index=df.columns.rename("column"),
    )

    if sort_descending:
        summary = summary.sort_values(
            by="missing_count",
            ascending=False,
            kind="stable",
        )
    return summary


def count_exact_duplicates(df: pd.DataFrame) -> int:
    """Return the count of exact duplicate rows (excluding first occurrences)."""
    if df.shape[0] == 0 or df.shape[1] == 0:
        return 0
    return int(df.duplicated(keep="first").sum())


def _summarize_dtype_subset(
    df: pd.DataFrame,
    *,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
) -> pd.DataFrame | None:
    """Return ``describe()`` for columns matching the dtype filter, or ``None``."""
    subset = df.select_dtypes(include=include, exclude=exclude)
    if subset.shape[1] == 0:
        return None
    return subset.describe()


def summarize_numeric_columns(df: pd.DataFrame) -> pd.DataFrame | None:
    """Generate ``df.describe()`` summary for numeric columns, or ``None`` if absent."""
    return _summarize_dtype_subset(df, include=["number"])


def summarize_categorical_columns(df: pd.DataFrame) -> pd.DataFrame | None:
    """Generate ``df.describe()`` summary for categorical/text/boolean columns, or ``None``."""
    return _summarize_dtype_subset(df, exclude=list(_NON_CATEGORICAL_DTYPES))


def summarize_datetime_columns(df: pd.DataFrame) -> pd.DataFrame | None:
    """Generate ``df.describe()`` summary for datetime columns, or ``None`` if absent."""
    return _summarize_dtype_subset(df, include=["datetime", "datetimetz"])


def profile_dataframe(
    df: pd.DataFrame,
    *,
    dataset_name: str = "<DataFrame>",
    sort_missing: bool = True,
) -> DatasetProfile:
    """Compute all initial profiling metrics for an in-memory pandas DataFrame."""
    rows, cols = df.shape
    missing_summary = summarize_missing_values(df, sort_descending=sort_missing)
    total_missing_cells = (
        int(missing_summary["missing_count"].sum()) if not missing_summary.empty else 0
    )

    return DatasetProfile(
        dataset_name=dataset_name,
        shape=(rows, cols),
        info_text=capture_dataframe_info(df),
        missing_summary=missing_summary,
        total_missing_cells=total_missing_cells,
        total_cells=rows * cols,
        duplicate_rows=count_exact_duplicates(df),
        numeric_summary=summarize_numeric_columns(df),
        categorical_summary=summarize_categorical_columns(df),
        datetime_summary=summarize_datetime_columns(df),
    )


def _format_section(
    title: str,
    body: str,
    *,
    width: int = DEFAULT_SECTION_WIDTH,
) -> str:
    """Format a report section with a consistent header and underline."""
    rule = "-" * width
    return f"{title}\n{rule}\n{body}"


def _format_table(
    df: pd.DataFrame,
    *,
    line_width: int = DEFAULT_TABLE_LINE_WIDTH,
    max_colwidth: int = DEFAULT_MAX_COLWIDTH,
    formatters: dict[str, Any] | None = None,
) -> str:
    """Render a DataFrame cleanly without truncating rows or columns."""
    return df.to_string(
        max_rows=None,
        max_cols=None,
        line_width=line_width,
        max_colwidth=max_colwidth,
        formatters=formatters,
    )


def _format_missing_section(
    profile: DatasetProfile,
    *,
    width: int,
    line_width: int,
) -> str:
    """Render the missing values summary overview and per-column table."""
    if profile.missing_summary.empty:
        return _format_section(
            "3. Missing Values per Column",
            "No columns found in the dataset.",
            width=width,
        )

    cols_with_missing = int((profile.missing_summary["missing_count"] > 0).sum())
    total_cols = len(profile.missing_summary)
    overall_missing_pct = (
        (profile.total_missing_cells / profile.total_cells) * 100.0
        if profile.total_cells > 0
        else 0.0
    )

    overview = (
        f"Columns with missing values : {cols_with_missing:,} / {total_cols:,}\n"
        f"Total missing cells         : {profile.total_missing_cells:,} / "
        f"{profile.total_cells:,} ({overall_missing_pct:.2f}%)"
    )

    display_df = profile.missing_summary.rename(
        columns={
            "dtype": "Dtype",
            "non_null_count": "Non-Null Count",
            "missing_count": "Missing Count",
            "missing_pct": "Missing (%)",
        }
    )
    table = _format_table(
        display_df,
        line_width=line_width,
        formatters={
            "Non-Null Count": "{:,}".format,
            "Missing Count": "{:,}".format,
            "Missing (%)": "{:.2f}%".format,
        },
    )
    return _format_section(
        "3. Missing Values per Column",
        f"{overview}\n\n{table}",
        width=width,
    )


def _format_describe_section(
    title: str,
    summary: pd.DataFrame | None,
    *,
    empty_message: str,
    width: int,
    line_width: int,
) -> str:
    """Render a ``df.describe()`` section or an empty-subset placeholder."""
    if summary is None:
        body = empty_message
    else:
        body = _format_table(summary, line_width=line_width)
    return _format_section(title, body, width=width)


def format_profile_report(
    profile: DatasetProfile,
    *,
    width: int = DEFAULT_SECTION_WIDTH,
    table_line_width: int = DEFAULT_TABLE_LINE_WIDTH,
) -> str:
    """Format a ``DatasetProfile`` into a readable multi-section text report."""
    rows, cols = profile.shape
    dup_pct = (profile.duplicate_rows / rows) * 100.0 if rows > 0 else 0.0
    unique_rows = rows - profile.duplicate_rows

    banner = "=" * width
    header = (
        f"{banner}\n"
        f"INITIAL DATA PROFILING REPORT\n"
        f"Dataset: {profile.dataset_name}\n"
        f"{banner}"
    )

    shape_body = (
        f"Rows (observations) : {rows:,}\n"
        f"Columns (features)  : {cols:,}\n"
        f"Shape               : ({rows}, {cols})\n"
        f"Total cells         : {profile.total_cells:,}"
    )

    duplicates_body = (
        f"Total exact duplicate rows : {profile.duplicate_rows:,} ({dup_pct:.2f}% of {rows:,} rows)\n"
        f"Unique rows                : {unique_rows:,}"
    )

    sections = [
        header,
        _format_section("1. Dataset Shape", shape_body, width=width),
        _format_section("2. Dataset Info (df.info())", profile.info_text, width=width),
        _format_missing_section(profile, width=width, line_width=table_line_width),
        _format_section("4. Exact Duplicate Rows", duplicates_body, width=width),
        _format_describe_section(
            "5. Numeric Columns Summary (df.describe())",
            profile.numeric_summary,
            empty_message="No numeric columns found in the dataset.",
            width=width,
            line_width=table_line_width,
        ),
        _format_describe_section(
            "6. Categorical Columns Summary (df.describe())",
            profile.categorical_summary,
            empty_message="No categorical columns found in the dataset.",
            width=width,
            line_width=table_line_width,
        ),
    ]

    if profile.datetime_summary is not None:
        sections.append(
            _format_describe_section(
                "7. Datetime Columns Summary (df.describe())",
                profile.datetime_summary,
                empty_message="No datetime columns found in the dataset.",
                width=width,
                line_width=table_line_width,
            )
        )

    return "\n\n".join(sections)


def profile_csv(
    file_path: str | Path,
    *,
    sep: str = ",",
    encoding: str | None = None,
    sort_missing: bool = True,
    **read_csv_kwargs: Any,
) -> DatasetProfile:
    """Load a CSV file and generate its ``DatasetProfile``."""
    df = load_dataset(
        file_path,
        sep=sep,
        encoding=encoding,
        **read_csv_kwargs,
    )
    return profile_dataframe(
        df,
        dataset_name=str(Path(file_path)),
        sort_missing=sort_missing,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the data profiler."""
    parser = argparse.ArgumentParser(
        description="Load a CSV dataset using pandas and generate an initial data profiling report."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(DEFAULT_DATASET_PATH),
        help=f"Path to the CSV file to profile (default: {DEFAULT_DATASET_PATH}).",
    )
    parser.add_argument(
        "--sep",
        default=",",
        help="Column delimiter passed to pandas.read_csv (default: ',').",
    )
    parser.add_argument(
        "--encoding",
        default=None,
        help="Optional file encoding passed to pandas.read_csv (e.g., utf-8, latin1).",
    )
    parser.add_argument(
        "--no-sort-missing",
        action="store_true",
        help="Preserve original column order in the missing values table instead of sorting descending.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output file path to save the generated report (UTF-8).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for generating and displaying the profiling report."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        profile = profile_csv(
            args.csv_path,
            sep=args.sep,
            encoding=args.encoding,
            sort_missing=not args.no_sort_missing,
        )
        report = format_profile_report(profile)
    except (FileNotFoundError, ValueError, OSError, UnicodeDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(report)

    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(report + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Error writing report to '{args.output}': {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
