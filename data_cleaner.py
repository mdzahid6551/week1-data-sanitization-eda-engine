"""Modular, pure initial data cleaning script for pandas DataFrames and CSV files.

Designed for pandas 3.0+ Copy-on-Write semantics:
    - Never mutates caller-owned DataFrames (`df = df.copy()` on entry).
    - Uses explicit column replacement and `pd.to_datetime(..., format="mixed")`
      to avoid chained-assignment and dtype/date-format inference warnings.
    - Returns both the cleaned DataFrame and a structured `CleaningReport` audit trail.

Usage (CLI):
    python data_cleaner.py path/to/your_dataset.csv -o cleaned_dataset.csv
    python data_cleaner.py data.csv --date-col signup_date --report-output cleaning_report.txt

Usage (Library):
    from data_cleaner import clean_data, format_cleaning_report

    cleaned_df, report = clean_data(raw_df)
    print(format_cleaning_report(report))
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from typing import Any, Literal

import pandas as pd

from data_profiler import DEFAULT_DATASET_PATH, load_dataset

DEFAULT_PLACEHOLDERS: frozenset[str] = frozenset({"nan", "none", "null", "n/a", ""})
DEFAULT_UPPER_ACRONYMS: frozenset[str] = frozenset(
    {
        "UPI", "COD", "EMI", "ATM", "GST", "SKU", "ID", "VIP",
        "SMB", "B2B", "B2C", "USA", "UK", "EU", "UAE", "INR", "USD", "EUR",
    }
)
DEFAULT_SECTION_WIDTH = 80

CaseStrategy = Literal["none", "canonical", "title", "lower", "upper"]
DateMissingStrategy = Literal["none", "drop", "median", "mode", "ffill", "bfill"]

_ID_TOKEN_SET: frozenset[str] = frozenset({"id", "idx", "uuid", "guid", "pk", "fk"})
_EXACT_ID_NAMES: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"index"}),
        frozenset({"key"}),
        frozenset({"sku"}),
    }
)
_QTY_ALIASES: frozenset[str] = frozenset(
    {"units", "units_sold", "qty", "quantity", "count", "item_count"}
)
_PRICE_ALIASES: frozenset[str] = frozenset(
    {"unit_price", "price", "price_per_unit", "rate"}
)
_TARGET_TOTAL_ALIASES: frozenset[str] = frozenset(
    {"revenue", "total", "total_amount", "total_price", "sales", "amount"}
)

# Select string/categorical columns consistently with data_profiler while avoiding
# pandas 3.0+ `include=['object']` deprecation warnings.
CATEGORICAL_EXCLUDE_DTYPES: tuple[str, ...] = (
    "number",
    "datetime",
    "datetimetz",
    "timedelta",
    "bool",
)

# Conservative date-like patterns for auto-detection (requires a 4-digit year or
# explicit month-name + day + 4-digit year to avoid misclassifying IDs, years, or versions).
_DATE_LIKE_PATTERN = re.compile(
    r"^(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?:[T\s]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
    r"|"
    r"\d{1,2}[-/.]\d{1,2}[-/.]\d{4}(?:\s+\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?"
    r"|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}(?:\s+.*)?$"
    r"|"
    r"\d{1,2}[-\s]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?[-\s]+\d{4}(?:\s+.*)?"
    r")$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DateParseAudit:
    """Audit record for a column parsed into datetime."""

    valid_count: int
    coerced_nat_count: int
    resulting_dtype: str


@dataclass(frozen=True)
class NumericImputationAudit:
    """Audit record for a numeric column imputed with its median."""

    imputed_count: int
    median_value: float
    cast_to_float: bool = False


@dataclass(frozen=True)
class CategoricalImputationAudit:
    """Audit record for a categorical/string column imputed with its mode."""

    imputed_count: int
    mode_value: Any


@dataclass(frozen=True)
class DateMissingAudit:
    """Audit record for handling missing/coerced ``NaT`` values in a datetime column."""

    strategy: str
    affected_count: int
    fill_value: str | None = None


@dataclass(frozen=True)
class DerivedColumnAudit:
    """Audit record for deriving missing numeric cells from arithmetic column pairs."""

    formula: str
    filled_count: int


@dataclass(frozen=True)
class CleaningReport:
    """Structured audit trail capturing every mutation performed by ``clean_data``."""

    dataset_name: str
    initial_shape: tuple[int, int]
    final_shape: tuple[int, int]
    placeholders_normalized: dict[str, int]
    parsed_dates: dict[str, DateParseAudit]
    duplicates_dropped: int
    imputed_numeric: dict[str, NumericImputationAudit]
    imputed_categorical: dict[str, CategoricalImputationAudit]
    skipped_all_missing_columns: tuple[str, ...]
    case_standardized: dict[str, int] = field(default_factory=dict)
    dates_handled: dict[str, DateMissingAudit] = field(default_factory=dict)
    derived_columns: dict[str, DerivedColumnAudit] = field(default_factory=dict)

    @property
    def total_placeholders_normalized(self) -> int:
        """Total number of placeholder values converted to ``pd.NA`` across columns."""
        return sum(self.placeholders_normalized.values())


def get_categorical_columns(df: pd.DataFrame) -> list[str]:
    """Return string/categorical column names excluding numeric, temporal, and boolean types."""
    return list(df.select_dtypes(exclude=list(CATEGORICAL_EXCLUDE_DTYPES)).columns)


def _normalize_placeholder_set(placeholders: Iterable[str]) -> frozenset[str]:
    """Normalize placeholder strings to lowercase trimmed tokens for matching."""
    return frozenset(token.strip().lower() for token in placeholders)


def _normalize_categorical_series(
    series: pd.Series,
    placeholder_set: frozenset[str],
    *,
    strip_whitespace: bool,
) -> pd.Series:
    """Normalize string placeholders inside a ``CategoricalDtype`` Series."""
    if not all(isinstance(cat, str) for cat in series.cat.categories):
        return series

    as_str = series.astype("string")
    if strip_whitespace:
        as_str = as_str.str.strip()

    mask = as_str.isna() | as_str.str.lower().isin(placeholder_set)
    cleaned_str = as_str.mask(mask, pd.NA)

    kept_categories = list(
        dict.fromkeys(
            normalized
            for cat in series.cat.categories
            for normalized in (cat.strip() if strip_whitespace else cat,)
            if normalized.lower() not in placeholder_set
        )
    )
    return pd.Series(
        pd.Categorical(cleaned_str, categories=kept_categories, ordered=series.cat.ordered),
        index=series.index,
        name=series.name,
    )


def _normalize_object_value(
    value: Any,
    placeholder_set: frozenset[str],
    *,
    strip_whitespace: bool,
) -> Any:
    """Normalize a single value inside an ``object``-dtype Series."""
    if pd.isna(value):
        return pd.NA
    if isinstance(value, str):
        cleaned = value.strip() if strip_whitespace else value
        return pd.NA if cleaned.lower() in placeholder_set else cleaned
    return value


def _normalize_series_placeholders(
    series: pd.Series,
    placeholder_set: frozenset[str],
    *,
    strip_whitespace: bool,
) -> tuple[pd.Series, int]:
    """Normalize placeholder strings to ``pd.NA`` in a single Series without warnings."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        cleaned = _normalize_categorical_series(
            series,
            placeholder_set,
            strip_whitespace=strip_whitespace,
        )
    elif isinstance(series.dtype, pd.StringDtype):
        working = series.str.strip() if strip_whitespace else series
        mask = working.isna() | working.str.lower().isin(placeholder_set)
        cleaned = working.mask(mask, pd.NA)
    else:
        cleaned = series.map(
            lambda val: _normalize_object_value(
                val,
                placeholder_set,
                strip_whitespace=strip_whitespace,
            )
        )

    newly_missing = int((cleaned.isna() & ~series.isna()).sum())
    return cleaned, newly_missing


def normalize_placeholders(
    df: pd.DataFrame,
    *,
    placeholders: Iterable[str] = DEFAULT_PLACEHOLDERS,
    strip_whitespace: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Convert placeholder strings (e.g. ``'nan'``, ``'none'``, ``'null'``, ``''``) to ``pd.NA``.

    Args:
        df: Input DataFrame (not modified).
        placeholders: Placeholder strings matched case-insensitively after optional stripping.
        strip_whitespace: Whether to strip leading/trailing whitespace on string values.

    Returns:
        Tuple of ``(cleaned_df, placeholders_normalized_per_column)``.
    """
    cleaned_df = df.copy()
    placeholder_set = _normalize_placeholder_set(placeholders)
    normalized_counts: dict[str, int] = {}

    for col in get_categorical_columns(cleaned_df):
        updated_series, count = _normalize_series_placeholders(
            cleaned_df[col],
            placeholder_set,
            strip_whitespace=strip_whitespace,
        )
        cleaned_df[col] = updated_series
        if count > 0:
            normalized_counts[col] = count

    return cleaned_df, normalized_counts


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    """Parse a Series into datetime using ``format='mixed'`` without inference warnings."""
    try:
        return pd.to_datetime(series, format="mixed", errors="coerce")
    except ValueError:
        # Mixed timezones require explicit UTC normalization.
        return pd.to_datetime(series, format="mixed", errors="coerce", utc=True)


def _is_auto_date_candidate(series: pd.Series, *, min_parse_ratio: float) -> bool:
    """Return True if a string/object Series predominantly contains date-like strings."""
    if not (isinstance(series.dtype, pd.StringDtype) or series.dtype == object):
        return False

    non_null = series.dropna()
    if non_null.empty:
        return False

    if series.dtype == object and not non_null.map(lambda val: isinstance(val, str)).all():
        return False

    as_str = non_null.astype("string").str.strip()
    pattern_ratio = float(as_str.str.match(_DATE_LIKE_PATTERN, na=False).mean())
    if pattern_ratio < min_parse_ratio:
        return False

    parsed = _parse_datetime_series(as_str)
    valid_ratio = float(parsed.notna().mean())
    return valid_ratio >= min_parse_ratio


def parse_date_columns(
    df: pd.DataFrame,
    *,
    date_columns: Sequence[str] | None = None,
    auto_detect: bool = True,
    min_parse_ratio: float = 0.8,
) -> tuple[pd.DataFrame, dict[str, DateParseAudit]]:
    """Parse explicit or auto-detected date columns into pandas datetime dtypes.

    Args:
        df: Input DataFrame (not modified).
        date_columns: Optional explicit column names to parse as dates.
        auto_detect: When ``date_columns`` is ``None``, automatically detect string
            columns matching conservative date patterns.
        min_parse_ratio: Minimum ratio of non-null values that must match and parse
            when ``auto_detect=True``.

    Returns:
        Tuple of ``(updated_df, parsed_dates_audit)``.

    Raises:
        ValueError: If any explicitly requested column does not exist in ``df``.
    """
    cleaned_df = df.copy()
    parsed_audit: dict[str, DateParseAudit] = {}

    if date_columns is not None:
        missing_cols = [col for col in date_columns if col not in cleaned_df.columns]
        if missing_cols:
            raise ValueError(f"Requested date columns not found in DataFrame: {missing_cols}")
        target_columns = list(dict.fromkeys(date_columns))
    elif auto_detect:
        target_columns = [
            col
            for col in get_categorical_columns(cleaned_df)
            if _is_auto_date_candidate(cleaned_df[col], min_parse_ratio=min_parse_ratio)
        ]
    else:
        target_columns = []

    for col in target_columns:
        original = cleaned_df[col]
        if pd.api.types.is_datetime64_any_dtype(original.dtype):
            continue
        parsed = _parse_datetime_series(original)
        cleaned_df[col] = parsed
        parsed_audit[col] = DateParseAudit(
            valid_count=int(parsed.notna().sum()),
            coerced_nat_count=int((parsed.isna() & ~original.isna()).sum()),
            resulting_dtype=str(parsed.dtype),
        )

    return cleaned_df, parsed_audit


def _is_id_column_name(name: str) -> bool:
    """Detect likely ID/key column names so identifier casing is preserved."""
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    tokens = [tok.lower() for tok in re.split(r"[^a-zA-Z0-9]+", camel_split) if tok]
    if not tokens:
        return False
    if tokens[0] in _ID_TOKEN_SET or tokens[-1] in _ID_TOKEN_SET:
        return True
    return len(tokens) == 1 and frozenset(tokens) in _EXACT_ID_NAMES


def _build_case_mapping(
    values: Sequence[str],
    *,
    strategy: CaseStrategy,
    acronym_set: frozenset[str] = DEFAULT_UPPER_ACRONYMS,
) -> dict[str, str]:
    """Compute a raw-to-normalized string mapping for one column under ``strategy``."""
    if strategy == "none" or not values:
        return {}

    if strategy in ("title", "lower", "upper"):
        transform = {
            "title": str.title,
            "lower": str.lower,
            "upper": str.upper,
        }[strategy]
        return {val: transform(val) for val in dict.fromkeys(values) if transform(val) != val}

    # Canonical strategy: unify case collisions and mixed-style text without disturbing
    # consistently styled lowercase/uppercase datasets or uppercase acronyms (e.g., UPI, SMB).
    groups: dict[str, dict[str, int]] = {}
    for val in values:
        key = val.lower()
        groups.setdefault(key, {})
        groups[key][val] = groups[key].get(val, 0) + 1

    has_collisions = any(len(variants) > 1 for variants in groups.values())
    title_count = sum(1 for val in values if val.istitle() and any(ch.isalpha() for ch in val))
    has_mixed_styles = title_count > 0 and any(
        (val.islower() or (val.isupper() and len(val) > 3)) and any(ch.isalpha() for ch in val)
        for val in values
    )

    if not has_collisions and not has_mixed_styles:
        return {}

    prefers_title = title_count > 0 or has_collisions
    mapping: dict[str, str] = {}
    for key, variants in groups.items():
        alpha_only = "".join(ch for ch in key if ch.isalpha())
        title_variant = key.title()
        upper_variant = key.upper()
        upper_count = variants.get(upper_variant, 0)
        lower_count = variants.get(key.lower(), 0)
        is_known_acronym = upper_variant in acronym_set and upper_count > 0
        is_dominant_short_upper = (
            len(alpha_only) <= 3
            and " " not in key
            and upper_count > lower_count
            and title_variant not in variants
        )
        if is_known_acronym or is_dominant_short_upper:
            chosen = upper_variant
        elif prefers_title:
            chosen = title_variant
        else:
            chosen = max(variants.items(), key=lambda kv: (kv[1], kv[0].istitle()))[0]

        for raw in variants:
            if raw != chosen:
                mapping[raw] = chosen
    return mapping


def standardize_text_case(
    df: pd.DataFrame,
    *,
    strategy: CaseStrategy = "canonical",
    column_strategies: Mapping[str, CaseStrategy] | None = None,
    preserve_acronyms: Iterable[str] = DEFAULT_UPPER_ACRONYMS,
    skip_id_columns: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Standardize string/categorical casing across columns on a DataFrame copy.

    Args:
        df: Input DataFrame (never mutated).
        strategy: Default casing rule (``'canonical'``, ``'title'``, ``'lower'``,
            ``'upper'``, or ``'none'``).
        column_strategies: Optional per-column overrides taking precedence over ``strategy``.
        preserve_acronyms: Uppercase acronyms preserved when encountered in canonical mode.
        skip_id_columns: If True, skip columns whose names match identifier patterns.

    Returns:
        Tuple of ``(updated_df, changed_counts_per_column)``.
    """
    valid_strategies = {"none", "canonical", "title", "lower", "upper"}
    if strategy not in valid_strategies:
        raise ValueError(f"Unsupported case strategy '{strategy}'. Expected one of {sorted(valid_strategies)}.")

    cleaned_df = df.copy()
    acronym_set = frozenset(tok.strip().upper() for tok in preserve_acronyms)
    overrides = dict(column_strategies or {})
    for col, col_strat in overrides.items():
        if col not in cleaned_df.columns:
            raise ValueError(f"Case strategy column '{col}' not found in DataFrame.")
        if col_strat not in valid_strategies:
            raise ValueError(f"Unsupported case strategy '{col_strat}' for column '{col}'.")

    changed_counts: dict[str, int] = {}

    for col in get_categorical_columns(cleaned_df):
        col_strat = overrides.get(col, strategy)
        if col_strat == "none":
            continue
        if skip_id_columns and col not in overrides and _is_id_column_name(col):
            continue

        series = cleaned_df[col]
        if isinstance(series.dtype, pd.CategoricalDtype):
            if not all(isinstance(cat, str) for cat in series.cat.categories):
                continue
            as_str = series.astype("string")
            non_null_vals = as_str.dropna().tolist()
            mapping = _build_case_mapping(
                non_null_vals,
                strategy=col_strat,
                acronym_set=acronym_set,
            )
            if not mapping:
                continue
            mapped_str = as_str.replace(mapping)
            mapped_cats = list(
                dict.fromkeys(mapping.get(cat, cat) for cat in series.cat.categories)
            )
            updated = pd.Series(
                pd.Categorical(mapped_str, categories=mapped_cats, ordered=series.cat.ordered),
                index=series.index,
                name=series.name,
            )
            changed = int((as_str != mapped_str).fillna(False).sum())
        else:
            non_null = series.dropna()
            str_vals = [val for val in non_null.tolist() if isinstance(val, str)]
            if not str_vals:
                continue
            mapping = _build_case_mapping(
                str_vals,
                strategy=col_strat,
                acronym_set=acronym_set,
            )
            if not mapping:
                continue
            updated = series.replace(mapping)
            changed = int((updated != series).fillna(False).sum())

        if changed > 0:
            cleaned_df[col] = updated
            changed_counts[col] = changed

    return cleaned_df, changed_counts


def handle_missing_dates(
    df: pd.DataFrame,
    *,
    strategy: DateMissingStrategy = "median",
) -> tuple[pd.DataFrame, dict[str, DateMissingAudit], tuple[str, ...]]:
    """Handle missing/coerced ``NaT`` values in datetime columns cleanly.

    Args:
        df: Input DataFrame (never mutated).
        strategy: One of ``'none'``, ``'drop'``, ``'median'``, ``'mode'``, ``'ffill'``, ``'bfill'``.

    Returns:
        Tuple of ``(updated_df, dates_handled_audit, skipped_all_missing_columns)``.
    """
    valid_strategies = {"none", "drop", "median", "mode", "ffill", "bfill"}
    if strategy not in valid_strategies:
        raise ValueError(
            f"Unsupported date missing strategy '{strategy}'. Expected one of {sorted(valid_strategies)}."
        )

    cleaned_df = df.copy()
    if strategy == "none":
        return cleaned_df, {}, ()

    audits: dict[str, DateMissingAudit] = {}
    skipped: list[str] = []
    dt_cols = list(cleaned_df.select_dtypes(include=["datetime", "datetimetz"]).columns)

    if strategy == "drop":
        for col in dt_cols:
            missing_count = int(cleaned_df[col].isna().sum())
            if missing_count == 0:
                continue
            cleaned_df = cleaned_df.loc[cleaned_df[col].notna()].reset_index(drop=True)
            audits[col] = DateMissingAudit(
                strategy="drop",
                affected_count=missing_count,
                fill_value=None,
            )
        return cleaned_df, audits, ()

    for col in dt_cols:
        series = cleaned_df[col]
        missing_count = int(series.isna().sum())
        if missing_count == 0:
            continue

        non_null = series.dropna()
        if non_null.empty:
            skipped.append(col)
            continue

        if strategy == "median":
            fill_ts = non_null.median()
            is_date_only = bool(
                (non_null.dt.hour == 0).all()
                and (non_null.dt.minute == 0).all()
                and (non_null.dt.second == 0).all()
                and (non_null.dt.microsecond == 0).all()
            )
            if is_date_only:
                fill_ts = fill_ts.normalize()
            cleaned_df[col] = series.fillna(fill_ts)
            fill_str: str | None = str(fill_ts)
        elif strategy == "mode":
            fill_ts = non_null.mode(dropna=True).iloc[0]
            cleaned_df[col] = series.fillna(fill_ts)
            fill_str = str(fill_ts)
        elif strategy == "ffill":
            cleaned_df[col] = series.ffill().bfill()
            fill_str = None
        else:  # bfill
            cleaned_df[col] = series.bfill().ffill()
            fill_str = None

        audits[col] = DateMissingAudit(
            strategy=strategy,
            affected_count=missing_count,
            fill_value=fill_str,
        )

    return cleaned_df, audits, tuple(skipped)


def _infer_product_rules(
    df: pd.DataFrame,
    *,
    min_match_ratio: float = 0.8,
) -> dict[str, tuple[str, str]]:
    """Detect ``target = qty * unit_price`` relationships verified against complete rows."""
    numeric_cols = [
        col
        for col in df.select_dtypes(include=["number"]).columns
        if not pd.api.types.is_complex_dtype(df[col].dtype)
    ]
    norm_map = {col.strip().lower(): col for col in numeric_cols}

    qty_col = next((norm_map[a] for a in sorted(_QTY_ALIASES) if a in norm_map), None)
    price_col = next((norm_map[a] for a in sorted(_PRICE_ALIASES) if a in norm_map), None)
    target_col = next((norm_map[a] for a in sorted(_TARGET_TOTAL_ALIASES) if a in norm_map), None)

    if not (qty_col and price_col and target_col):
        return {}
    if len({qty_col, price_col, target_col}) < 3:
        return {}

    valid_mask = df[target_col].notna() & df[qty_col].notna() & df[price_col].notna()
    if not valid_mask.any():
        return {}

    actual = df.loc[valid_mask, target_col].astype("float64")
    expected = (
        df.loc[valid_mask, qty_col].astype("float64")
        * df.loc[valid_mask, price_col].astype("float64")
    )
    matches = (actual - expected).abs() <= (1e-4 + 1e-4 * expected.abs())
    if float(matches.mean()) >= min_match_ratio:
        return {target_col: (qty_col, price_col)}
    return {}


def derive_missing_products(
    df: pd.DataFrame,
    *,
    rules: Mapping[str, tuple[str, str]] | None = None,
    auto_detect: bool = True,
    min_match_ratio: float = 0.8,
) -> tuple[pd.DataFrame, dict[str, DerivedColumnAudit]]:
    """Fill missing numeric target values from ``left * right`` before median imputation.

    Args:
        df: Input DataFrame (never mutated).
        rules: Explicit mapping ``{target_col: (left_col, right_col)}``.
        auto_detect: When ``rules`` is ``None``, safely infer verified ``qty * unit_price``
            totals when complete rows agree at or above ``min_match_ratio``.
        min_match_ratio: Agreement ratio required for auto-inferred product rules.

    Returns:
        Tuple of ``(updated_df, derived_columns_audit)``.
    """
    cleaned_df = df.copy()
    active_rules: dict[str, tuple[str, str]] = {}

    if rules is not None:
        for target, pair in rules.items():
            left, right = pair
            for col in (target, left, right):
                if col not in cleaned_df.columns:
                    raise ValueError(f"Derived product column '{col}' not found in DataFrame.")
                dtype = cleaned_df[col].dtype
                if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
                    raise ValueError(f"Derived product column '{col}' must be numeric, got {dtype}.")
            active_rules[target] = (left, right)
    elif auto_detect:
        active_rules = _infer_product_rules(cleaned_df, min_match_ratio=min_match_ratio)

    audits: dict[str, DerivedColumnAudit] = {}
    for target, (left, right) in active_rules.items():
        series = cleaned_df[target]
        mask = series.isna() & cleaned_df[left].notna() & cleaned_df[right].notna()
        if not mask.any():
            continue

        product = cleaned_df[left].astype("float64") * cleaned_df[right].astype("float64")
        if pd.api.types.is_integer_dtype(series.dtype):
            new_vals = product[mask]
            if bool((new_vals % 1 == 0).all()):
                target_dtype = series.dtype if isinstance(series.dtype, pd.api.extensions.ExtensionDtype) else "int64"
                cleaned_df[target] = series.where(~mask, product.round().astype(target_dtype))
            else:
                cleaned_df[target] = series.astype("Float64").where(~mask, product.astype("Float64"))
        else:
            cleaned_df[target] = series.where(~mask, product.astype(series.dtype))

        audits[target] = DerivedColumnAudit(
            formula=f"{left} * {right}",
            filled_count=int(mask.sum()),
        )

    return cleaned_df, audits


def drop_exact_duplicates(
    df: pd.DataFrame,
    *,
    ignore_index: bool = True,
) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows (keeping the first occurrence).

    Args:
        df: Input DataFrame (not modified).
        ignore_index: Whether to reset the row index after dropping duplicates.

    Returns:
        Tuple of ``(deduplicated_df, duplicates_dropped_count)``.
    """
    if df.shape[0] == 0 or df.shape[1] == 0:
        return df.copy(), 0
    deduped = df.drop_duplicates(keep="first", ignore_index=ignore_index)
    dropped = len(df) - len(deduped)
    return deduped, dropped


def impute_numeric_medians(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, NumericImputationAudit], tuple[str, ...]]:
    """Impute missing values in numeric columns using each column's median.

    Nullable integer columns (e.g. ``Int64``) whose median has a fractional part are
    promoted cleanly to nullable ``Float64`` to avoid lossy casting or ``TypeError``.

    Returns:
        Tuple of ``(updated_df, imputed_numeric_audit, skipped_all_missing_columns)``.
    """
    cleaned_df = df.copy()
    imputed: dict[str, NumericImputationAudit] = {}
    skipped: list[str] = []

    for col in cleaned_df.select_dtypes(include=["number"]).columns:
        series = cleaned_df[col]
        if pd.api.types.is_complex_dtype(series.dtype):
            continue

        missing_count = int(series.isna().sum())
        if missing_count == 0:
            continue
        if missing_count == len(series):
            skipped.append(col)
            continue

        median_val = float(series.median())
        cast_to_float = False
        if pd.api.types.is_integer_dtype(series.dtype) and not median_val.is_integer():
            cleaned_df[col] = series.astype("Float64").fillna(median_val)
            cast_to_float = True
        else:
            fill_value: int | float = (
                int(median_val)
                if pd.api.types.is_integer_dtype(series.dtype) and median_val.is_integer()
                else median_val
            )
            cleaned_df[col] = series.fillna(fill_value)

        imputed[col] = NumericImputationAudit(
            imputed_count=missing_count,
            median_value=median_val,
            cast_to_float=cast_to_float,
        )

    return cleaned_df, imputed, tuple(skipped)


def impute_categorical_modes(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, CategoricalImputationAudit], tuple[str, ...]]:
    """Impute missing values in string/categorical columns using each column's mode.

    Returns:
        Tuple of ``(updated_df, imputed_categorical_audit, skipped_all_missing_columns)``.
    """
    cleaned_df = df.copy()
    imputed: dict[str, CategoricalImputationAudit] = {}
    skipped: list[str] = []

    for col in get_categorical_columns(cleaned_df):
        series = cleaned_df[col]
        missing_count = int(series.isna().sum())
        if missing_count == 0:
            continue

        modes = series.mode(dropna=True)
        if modes.empty:
            skipped.append(col)
            continue

        mode_val = modes.iloc[0]
        cleaned_df[col] = series.fillna(mode_val)
        imputed[col] = CategoricalImputationAudit(
            imputed_count=missing_count,
            mode_value=mode_val,
        )

    return cleaned_df, imputed, tuple(skipped)


def clean_data(
    df: pd.DataFrame,
    *,
    dataset_name: str = "<DataFrame>",
    date_columns: Sequence[str] | None = None,
    auto_parse_dates: bool = True,
    min_date_parse_ratio: float = 0.8,
    placeholders: Iterable[str] = DEFAULT_PLACEHOLDERS,
    strip_whitespace: bool = True,
    case_strategy: CaseStrategy = "canonical",
    column_case_strategies: Mapping[str, CaseStrategy] | None = None,
    date_missing_strategy: DateMissingStrategy = "median",
    derived_products: Mapping[str, tuple[str, str]] | None = None,
    auto_derive_products: bool = True,
    remove_duplicates: bool = True,
    impute_numeric: bool = True,
    impute_categorical: bool = True,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Run the full pure data cleaning pipeline on a DataFrame copy.

    Pipeline stages:
        1. Copy the input DataFrame so raw inputs remain untouched.
        2. Normalize placeholder strings (``nan``, ``none``, ``null``, ``n/a``, ``""``) to ``pd.NA``.
        3. Parse explicit or auto-detected date columns into datetime dtypes.
        4. Standardize categorical/string casing (canonicalizing case collisions).
        5. Drop exact duplicate rows (before imputation so duplicates do not skew stats).
        6. Handle missing/coerced ``NaT`` date values (median/mode/drop/ffill/bfill).
        7. Derive missing arithmetic totals (e.g. ``Revenue = Units_Sold * Unit_Price``).
        8. Impute remaining missing numeric values with medians and categoricals with modes.

    Returns:
        Tuple of ``(cleaned_df, CleaningReport)``.
    """
    df = df.copy()
    initial_shape = df.shape

    df, placeholders_normalized = normalize_placeholders(
        df,
        placeholders=placeholders,
        strip_whitespace=strip_whitespace,
    )

    df, parsed_dates = parse_date_columns(
        df,
        date_columns=date_columns,
        auto_detect=auto_parse_dates,
        min_parse_ratio=min_date_parse_ratio,
    )

    df, case_standardized = standardize_text_case(
        df,
        strategy=case_strategy,
        column_strategies=column_case_strategies,
    )

    duplicates_dropped = 0
    if remove_duplicates:
        df, duplicates_dropped = drop_exact_duplicates(df)

    df, dates_handled, skipped_dates = handle_missing_dates(
        df,
        strategy=date_missing_strategy,
    )

    df, derived_columns = derive_missing_products(
        df,
        rules=derived_products,
        auto_detect=auto_derive_products,
    )

    imputed_numeric: dict[str, NumericImputationAudit] = {}
    skipped_numeric: tuple[str, ...] = ()
    if impute_numeric:
        df, imputed_numeric, skipped_numeric = impute_numeric_medians(df)

    imputed_categorical: dict[str, CategoricalImputationAudit] = {}
    skipped_categorical: tuple[str, ...] = ()
    if impute_categorical:
        df, imputed_categorical, skipped_categorical = impute_categorical_modes(df)

    skipped_all = tuple(dict.fromkeys([*skipped_dates, *skipped_numeric, *skipped_categorical]))

    report = CleaningReport(
        dataset_name=dataset_name,
        initial_shape=initial_shape,
        final_shape=df.shape,
        placeholders_normalized=placeholders_normalized,
        parsed_dates=parsed_dates,
        duplicates_dropped=duplicates_dropped,
        imputed_numeric=imputed_numeric,
        imputed_categorical=imputed_categorical,
        skipped_all_missing_columns=skipped_all,
        case_standardized=case_standardized,
        dates_handled=dates_handled,
        derived_columns=derived_columns,
    )
    return df, report


def clean_csv(
    file_path: str | Path,
    *,
    sep: str = ",",
    encoding: str | None = None,
    output_csv_path: str | Path | None = None,
    **clean_kwargs: Any,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Load a CSV file, clean it with ``clean_data``, and optionally save the output CSV."""
    raw_df = load_dataset(file_path, sep=sep, encoding=encoding)
    cleaned_df, report = clean_data(
        raw_df,
        dataset_name=str(Path(file_path)),
        **clean_kwargs,
    )

    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(out_path, index=False, encoding="utf-8")

    return cleaned_df, report


def _format_section(title: str, body: str, *, width: int = DEFAULT_SECTION_WIDTH) -> str:
    """Format a report section with a consistent header and underline."""
    return f"{title}\n{'-' * width}\n{body}"


def format_cleaning_report(
    report: CleaningReport,
    *,
    width: int = DEFAULT_SECTION_WIDTH,
) -> str:
    """Render a ``CleaningReport`` into a clean human-readable audit summary."""
    banner = "=" * width
    header = (
        f"{banner}\n"
        f"DATA CLEANING AUDIT REPORT\n"
        f"Dataset: {report.dataset_name}\n"
        f"{banner}"
    )

    in_rows, in_cols = report.initial_shape
    out_rows, out_cols = report.final_shape
    overview_body = (
        f"Initial shape              : ({in_rows:,}, {in_cols:,})\n"
        f"Final shape                : ({out_rows:,}, {out_cols:,})\n"
        f"Exact duplicates dropped   : {report.duplicates_dropped:,}\n"
        f"Placeholders normalized    : {report.total_placeholders_normalized:,}"
    )

    if report.placeholders_normalized:
        placeholder_lines = [
            f"  - {col}: {count:,} converted to pd.NA"
            for col, count in report.placeholders_normalized.items()
        ]
        placeholder_body = "\n".join(placeholder_lines)
    else:
        placeholder_body = "No string placeholders normalized."

    if report.parsed_dates:
        date_lines = [
            (
                f"  - {col}: {audit.valid_count:,} valid timestamps "
                f"({audit.coerced_nat_count:,} coerced to NaT) -> {audit.resulting_dtype}"
            )
            for col, audit in report.parsed_dates.items()
        ]
        date_body = "\n".join(date_lines)
    else:
        date_body = "No date columns parsed."

    if report.imputed_numeric:
        num_lines = []
        for col, audit in report.imputed_numeric.items():
            cast_note = " [cast Int -> Float64]" if audit.cast_to_float else ""
            num_lines.append(
                f"  - {col}: filled {audit.imputed_count:,} missing with median "
                f"{audit.median_value:g}{cast_note}"
            )
        num_body = "\n".join(num_lines)
    else:
        num_body = "No numeric columns required median imputation."

    if report.imputed_categorical:
        cat_lines = [
            f"  - {col}: filled {audit.imputed_count:,} missing with mode {audit.mode_value!r}"
            for col, audit in report.imputed_categorical.items()
        ]
        cat_body = "\n".join(cat_lines)
    else:
        cat_body = "No categorical columns required mode imputation."

    sections = [
        header,
        _format_section("1. Cleaning Overview", overview_body, width=width),
        _format_section("2. Placeholder Normalization", placeholder_body, width=width),
        _format_section("3. Date Parsing", date_body, width=width),
        _format_section("4. Numeric Median Imputation", num_body, width=width),
        _format_section("5. Categorical Mode Imputation", cat_body, width=width),
    ]

    if report.case_standardized:
        case_body = "\n".join(
            f"  - {col}: standardized {count:,} value(s)"
            for col, count in report.case_standardized.items()
        )
        sections.append(_format_section("Case Normalization", case_body, width=width))

    if report.dates_handled:
        date_handle_lines = []
        for col, audit in report.dates_handled.items():
            fill_note = f" with {audit.fill_value}" if audit.fill_value is not None else ""
            date_handle_lines.append(
                f"  - {col}: {audit.strategy} applied to {audit.affected_count:,} NaT row(s){fill_note}"
            )
        sections.append(
            _format_section("Missing Date Handling", "\n".join(date_handle_lines), width=width)
        )

    if report.derived_columns:
        derived_body = "\n".join(
            f"  - {col}: derived {audit.filled_count:,} missing value(s) via ({audit.formula})"
            for col, audit in report.derived_columns.items()
        )
        sections.append(_format_section("Derived Arithmetic Columns", derived_body, width=width))

    if report.skipped_all_missing_columns:
        skipped_body = "\n".join(
            f"  - {col}: skipped (100% missing values)"
            for col in report.skipped_all_missing_columns
        )
        sections.append(
            _format_section("Skipped All-Missing Columns", skipped_body, width=width)
        )

    return "\n\n".join(sections)


def parse_derived_product_spec(spec: str) -> tuple[str, tuple[str, str]]:
    """Parse ``Target=FactorA*FactorB`` CLI spec into ``(target, (factor_a, factor_b))``."""
    if "=" not in spec or "*" not in spec.split("=", 1)[1]:
        raise argparse.ArgumentTypeError(
            f"Invalid --derive-product '{spec}'. Expected format 'Target=ColA*ColB'."
        )
    target, expr = spec.split("=", 1)
    left, right = expr.split("*", 1)
    target, left, right = target.strip(), left.strip(), right.strip()
    if not (target and left and right):
        raise argparse.ArgumentTypeError(
            f"Column names cannot be empty in --derive-product '{spec}'."
        )
    return target, (left, right)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the data cleaner."""
    parser = argparse.ArgumentParser(
        description="Clean a CSV dataset without mutating inputs and print a structured audit report."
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
        help="Optional file encoding passed to pandas.read_csv (e.g., utf-8, latin1).",
    )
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
        "--no-strip-whitespace",
        action="store_true",
        help="Disable stripping leading/trailing whitespace on string columns.",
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
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output path to save the cleaned CSV file (UTF-8).",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Optional output path to save the cleaning audit report (UTF-8).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for cleaning a CSV file and printing its audit report."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        _, report = clean_csv(
            args.csv_path,
            sep=args.sep,
            encoding=args.encoding,
            output_csv_path=args.output,
            date_columns=args.date_columns,
            auto_parse_dates=not args.no_auto_dates,
            strip_whitespace=not args.no_strip_whitespace,
            case_strategy=args.case_strategy,
            date_missing_strategy=args.date_missing_strategy,
            derived_products=dict(args.derived_products) if args.derived_products else None,
            auto_derive_products=not args.no_auto_derive,
        )
        formatted_report = format_cleaning_report(report)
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
