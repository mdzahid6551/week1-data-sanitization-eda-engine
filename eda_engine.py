"""Modular automated Exploratory Data Analysis (EDA) engine and plotting pipeline.

Headless-safe by design:
    - Enforces ``matplotlib.use("Agg")`` before importing ``pyplot``.
    - Always closes every created Figure inside a ``try ... finally: plt.close(fig)``
      block to prevent memory leaks or ``More than 20 figures have been opened``
      warnings under ``python -W error``.

Automatic Feature Selection with Explicit CLI/API Overrides:
    1. Distribution Plot (Histogram + pure-NumPy Gaussian KDE + Mean/Median lines):
       Uses explicit ``metric`` if provided; otherwise selects the non-ID numeric
       column with highest sample variance.
    2. Categorical Breakdown (Horizontal Bar Plot of Group Totals or Means):
       Uses explicit ``category`` + ``metric`` if provided; otherwise selects a
       non-ID categorical/string column with 2-15 unique levels.
    3. Numeric Correlation Heatmap (Pearson r):
       Includes all non-constant, non-ID, non-boolean numeric columns so zero-variance
       NaN rows never pollute the matrix, and renders a 300-DPI annotated heatmap.

Usage (CLI):
    python eda_engine.py final_dataset.csv -o eda_outputs
    python eda_engine.py final_dataset.csv --metric price --category segment --agg mean

Usage (Library):
    from eda_engine import format_eda_report, run_eda

    report = run_eda(final_df, output_dir="eda_outputs")
    print(format_eda_report(report))
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sys
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_cleaner import get_categorical_columns
from data_profiler import DEFAULT_DATASET_PATH, load_dataset
from outlier_handler import is_binary_numeric_series

DEFAULT_OUTPUT_DIR = Path("eda_outputs")
DEFAULT_DPI = 300
DEFAULT_MIN_CATEGORY_LEVELS = 2
DEFAULT_MAX_CATEGORY_LEVELS = 15
DEFAULT_SECTION_WIDTH = 80

_ID_TOKEN_SET: frozenset[str] = frozenset({"id", "idx", "uuid", "guid", "pk", "fk"})
_EXACT_ID_NAMES: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"index"}),
        frozenset({"key"}),
        frozenset({"sku"}),
    }
)


@dataclass(frozen=True)
class DistributionInsight:
    """Audit record and descriptive statistics for the primary numeric distribution."""

    metric_column: str
    count: int
    mean: float
    median: float
    std: float
    skewness: float
    skewness_direction: str
    plot_path: Path | None


@dataclass(frozen=True)
class CategoryBreakdownInsight:
    """Audit record for the grouped categorical bar breakdown."""

    category_column: str
    metric_column: str
    aggregation: str
    group_count: int
    top_category: str
    top_value: float
    top_share_pct: float
    group_values: dict[str, float]
    plot_path: Path | None


@dataclass(frozen=True)
class CorrelationInsight:
    """Audit record for the numeric Pearson correlation matrix and extremes."""

    columns: tuple[str, ...]
    correlation_matrix: pd.DataFrame
    strongest_positive: tuple[str, str, float] | None
    strongest_negative: tuple[str, str, float] | None
    skipped_columns: dict[str, str]
    plot_path: Path | None


@dataclass(frozen=True)
class EDAReport:
    """Structured audit trail containing all EDA insights and saved 300-DPI artifacts."""

    dataset_name: str
    shape: tuple[int, int]
    output_dir: Path
    distribution: DistributionInsight | None
    categorical_breakdown: CategoryBreakdownInsight | None
    correlation: CorrelationInsight | None
    generated_plots: tuple[Path, ...]
    insights: tuple[str, ...]
    skipped_sections: dict[str, str]


def _tokenize_column_name(name: str) -> list[str]:
    """Split snake_case, kebab-case, spaces, and camelCase into lowercase tokens."""
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    return [tok.lower() for tok in re.split(r"[^a-zA-Z0-9]+", camel_split) if tok]


def is_id_like_column(df: pd.DataFrame, column: str) -> bool:
    """Detect likely identifier columns by token naming or long 1-step integer sequences."""
    tokens = _tokenize_column_name(column)
    if not tokens:
        return False
    if tokens[0] in _ID_TOKEN_SET or tokens[-1] in _ID_TOKEN_SET:
        return True
    if len(tokens) == 1 and frozenset(tokens) in _EXACT_ID_NAMES:
        return True

    series = df[column]
    if pd.api.types.is_integer_dtype(series.dtype):
        non_null = series.dropna()
        if len(non_null) >= 20 and non_null.is_monotonic_increasing:
            diffs = non_null.diff().dropna()
            if not diffs.empty and bool((diffs == 1).all()):
                return True
    return False


def _validate_real_numeric_column(df: pd.DataFrame, column: str) -> None:
    """Validate that ``column`` exists and holds real numeric values."""
    if column not in df.columns:
        raise ValueError(f"Metric column '{column}' not found in DataFrame.")
    dtype = df[column].dtype
    if (
        not pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
    ):
        raise ValueError(f"Column '{column}' must have a real numeric dtype, got {dtype}.")
    if df[column].dropna().empty:
        raise ValueError(f"Metric column '{column}' contains only missing values.")


def select_primary_metric(
    df: pd.DataFrame,
    *,
    metric: str | None = None,
) -> str | None:
    """Select the primary numeric metric column (explicit override or highest variance)."""
    if metric is not None:
        _validate_real_numeric_column(df, metric)
        return metric

    candidates: list[tuple[int, float, int, str]] = []
    for idx, col in enumerate(df.select_dtypes(include=["number"]).columns):
        series = df[col]
        if pd.api.types.is_complex_dtype(series.dtype):
            continue
        if is_id_like_column(df, col) or is_binary_numeric_series(series):
            continue

        non_null = series.dropna()
        if len(non_null) < 2:
            continue

        variance = float(non_null.astype("float64").var(ddof=1))
        if not math.isfinite(variance) or variance <= 0.0:
            continue

        # Prefer columns with >2 unique levels and floating dtypes over discrete 2-level ints.
        tier = 2 if (pd.api.types.is_float_dtype(series.dtype) or non_null.nunique() > 2) else 1
        candidates.append((tier, variance, -idx, col))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    return candidates[0][3]


def select_categorical_column(
    df: pd.DataFrame,
    *,
    category: str | None = None,
    min_levels: int = DEFAULT_MIN_CATEGORY_LEVELS,
    max_levels: int = DEFAULT_MAX_CATEGORY_LEVELS,
) -> str | None:
    """Select a categorical/string column (explicit override or 2-15 unique non-ID levels)."""
    if category is not None:
        if category not in df.columns:
            raise ValueError(f"Category column '{category}' not found in DataFrame.")
        if df[category].dropna().empty:
            raise ValueError(f"Category column '{category}' contains only missing values.")
        return category

    candidates: list[tuple[int, int, int, str]] = []
    for idx, col in enumerate(get_categorical_columns(df)):
        if is_id_like_column(df, col):
            continue
        n_unique = int(df[col].nunique(dropna=True))
        if min_levels <= n_unique <= max_levels:
            # Prefer multi-category columns (>=3 levels) with compact level counts first.
            tier = 0 if n_unique >= 3 else 1
            candidates.append((tier, n_unique, idx, col))

    if not candidates:
        return None

    candidates.sort()
    return candidates[0][3]


def select_correlation_columns(
    df: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    exclude_columns: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Select non-constant, non-ID, non-boolean numeric columns for Pearson correlation."""
    excluded_set = set(exclude_columns or ())
    skipped: dict[str, str] = {}
    selected: list[str] = []

    if columns is not None:
        candidate_cols = list(dict.fromkeys(columns))
        missing = [col for col in candidate_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Correlation columns not found in DataFrame: {missing}")
    else:
        candidate_cols = list(df.columns)

    for col in candidate_cols:
        series = df[col]
        if col in excluded_set:
            if pd.api.types.is_numeric_dtype(series.dtype):
                skipped[col] = "excluded"
            continue

        if pd.api.types.is_bool_dtype(series.dtype):
            skipped[col] = "boolean_dtype"
            continue

        if not pd.api.types.is_numeric_dtype(series.dtype):
            if columns is not None:
                raise ValueError(f"Correlation column '{col}' must be numeric, got {series.dtype}.")
            continue

        if pd.api.types.is_complex_dtype(series.dtype):
            skipped[col] = "complex_dtype"
            continue

        if columns is None and is_id_like_column(df, col):
            skipped[col] = "id_like"
            continue

        non_null = series.dropna()
        if len(non_null) < 2:
            skipped[col] = "insufficient_non_null"
            continue

        std_val = float(non_null.astype("float64").std(ddof=1))
        if not math.isfinite(std_val) or std_val <= 0.0:
            skipped[col] = "zero_variance"
            continue

        selected.append(col)

    return selected, skipped


def compute_gaussian_kde(
    values: np.ndarray,
    *,
    grid_size: int = 300,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute a pure-NumPy Gaussian KDE curve using Silverman's bandwidth rule."""
    if values.size < 2:
        return None
    std = float(np.std(values, ddof=1))
    if not math.isfinite(std) or std <= 0.0:
        return None

    q75, q25 = np.percentile(values, [75, 25])
    iqr = float(q75 - q25)
    scale = min(std, iqr / 1.34) if iqr > 0.0 else std
    if scale <= 0.0:
        scale = std

    bandwidth = 0.9 * scale * (values.size ** (-0.2))
    if not math.isfinite(bandwidth) or bandwidth <= 0.0:
        return None

    x_min = float(np.min(values))
    x_max = float(np.max(values))
    if x_min == x_max:
        return None

    grid = np.linspace(x_min, x_max, grid_size)
    standardized = (grid[:, None] - values[None, :]) / bandwidth
    density = np.mean(np.exp(-0.5 * (standardized ** 2)), axis=1) / (
        bandwidth * math.sqrt(2.0 * math.pi)
    )
    return grid, density


def _classify_skewness(skew_value: float, *, count: int, std: float) -> str:
    """Classify numeric distribution skewness direction."""
    if count < 3:
        return "insufficient samples"
    if std <= 0.0:
        return "constant"
    if skew_value > 0.5:
        return "right-skewed (positive)"
    if skew_value < -0.5:
        return "left-skewed (negative)"
    return "approximately symmetric"


def generate_distribution_plot(
    df: pd.DataFrame,
    metric_column: str,
    output_path: str | Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> DistributionInsight:
    """Render a 300-DPI histogram + KDE + mean/median plot for ``metric_column``."""
    _validate_real_numeric_column(df, metric_column)
    non_null = df[metric_column].dropna().astype("float64")
    values = non_null.to_numpy(dtype=float)

    count = int(values.size)
    mean_val = float(np.mean(values))
    median_val = float(np.median(values))
    std_val = float(np.std(values, ddof=1)) if count >= 2 else 0.0

    raw_skew = float(non_null.skew()) if count >= 3 and std_val > 0.0 else 0.0
    skew_val = raw_skew if math.isfinite(raw_skew) else 0.0
    skew_dir = _classify_skewness(skew_val, count=count, std=std_val)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    try:
        bins: int | str = 1 if np.ptp(values) == 0 else "auto"
        ax.hist(
            values,
            bins=bins,
            density=True,
            color="#4C78A8",
            alpha=0.55,
            edgecolor="white",
            linewidth=0.8,
            label="Histogram (density)",
        )

        kde_result = compute_gaussian_kde(values)
        if kde_result is not None:
            grid, density = kde_result
            ax.plot(grid, density, color="#1F3B5C", linewidth=2.2, label="Gaussian KDE")

        ax.axvline(
            mean_val,
            color="#E45756",
            linestyle="--",
            linewidth=2.0,
            label=f"Mean: {mean_val:,.2f}",
        )
        ax.axvline(
            median_val,
            color="#2E8B57",
            linestyle="-.",
            linewidth=2.0,
            label=f"Median: {median_val:,.2f}",
        )

        ax.set_title(
            f"Distribution of {metric_column}\nSkewness: {skew_val:+.2f} ({skew_dir})",
            fontsize=12,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel(metric_column)
        ax.set_ylabel("Density")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)

    return DistributionInsight(
        metric_column=metric_column,
        count=count,
        mean=mean_val,
        median=median_val,
        std=std_val,
        skewness=skew_val,
        skewness_direction=skew_dir,
        plot_path=out_path,
    )


def generate_categorical_breakdown_plot(
    df: pd.DataFrame,
    category_column: str,
    metric_column: str,
    output_path: str | Path,
    *,
    agg: Literal["sum", "mean"] = "sum",
    dpi: int = DEFAULT_DPI,
) -> CategoryBreakdownInsight:
    """Render a 300-DPI grouped bar plot of ``metric_column`` across ``category_column``."""
    if category_column not in df.columns:
        raise ValueError(f"Category column '{category_column}' not found in DataFrame.")
    _validate_real_numeric_column(df, metric_column)
    if agg not in ("sum", "mean"):
        raise ValueError(f"Unsupported aggregation '{agg}'; expected 'sum' or 'mean'.")

    valid_df = df[[category_column, metric_column]].dropna()
    if valid_df.empty:
        raise ValueError(
            f"No non-null pairs available for category '{category_column}' and metric '{metric_column}'."
        )

    grouped_sum = valid_df.groupby(category_column, observed=True)[metric_column].sum()
    grouped_mean = valid_df.groupby(category_column, observed=True)[metric_column].mean()
    target_series = (grouped_sum if agg == "sum" else grouped_mean).sort_values(ascending=False)

    labels = [str(idx) for idx in target_series.index]
    values = [float(val) for val in target_series.to_numpy(dtype=float)]
    group_values = dict(zip(labels, values))

    top_idx = target_series.index[0]
    top_category = str(top_idx)
    top_value = float(target_series.iloc[0])

    # Compute share % of total metric volume across groups safely.
    top_volume = float(grouped_sum.loc[top_idx])
    grand_total = float(grouped_sum.sum())
    if grand_total > 0.0 and bool((grouped_sum >= 0).all()):
        top_share_pct = (top_volume / grand_total) * 100.0
    else:
        abs_total = float(grouped_sum.abs().sum())
        top_share_pct = (abs(top_volume) / abs_total) * 100.0 if abs_total > 0.0 else 0.0

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig_height = max(4.5, 0.45 * len(labels) + 1.8)
    fig, ax = plt.subplots(figsize=(8.8, fig_height))
    try:
        y_pos = np.arange(len(labels))
        colors = ["#2B5C8F" if i == 0 else "#729ECE" for i in range(len(labels))]
        bars = ax.barh(y_pos, values, color=colors, edgecolor="white", height=0.65)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()

        value_span = (max(values) - min(values)) if len(values) > 1 else abs(values[0])
        offset = max(value_span * 0.015, 1e-6)
        for bar, val in zip(bars, values):
            x_text = val + offset if val >= 0 else val - offset
            ha = "left" if val >= 0 else "right"
            ax.text(
                x_text,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:,.2f}",
                va="center",
                ha=ha,
                fontsize=9,
            )

        ax.margins(x=0.2)
        agg_label = "Total" if agg == "sum" else "Average"
        ax.set_title(
            f"{agg_label} {metric_column} by {category_column}",
            fontsize=12,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel(f"{agg_label} {metric_column}")
        ax.set_ylabel(category_column)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)

    return CategoryBreakdownInsight(
        category_column=category_column,
        metric_column=metric_column,
        aggregation=agg,
        group_count=len(labels),
        top_category=top_category,
        top_value=top_value,
        top_share_pct=top_share_pct,
        group_values=group_values,
        plot_path=out_path,
    )


def _extract_correlation_extremes(
    corr_matrix: pd.DataFrame,
) -> tuple[tuple[str, str, float] | None, tuple[str, str, float] | None]:
    """Find strongest positive and negative off-diagonal Pearson pairs."""
    cols = list(corr_matrix.columns)
    strongest_pos: tuple[str, str, float] | None = None
    strongest_neg: tuple[str, str, float] | None = None

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_matrix.iloc[i, j])
            if not math.isfinite(val):
                continue
            if val > 0.0 and (strongest_pos is None or val > strongest_pos[2]):
                strongest_pos = (cols[i], cols[j], val)
            if val < 0.0 and (strongest_neg is None or val < strongest_neg[2]):
                strongest_neg = (cols[i], cols[j], val)

    return strongest_pos, strongest_neg


def generate_correlation_heatmap(
    df: pd.DataFrame,
    numeric_columns: Sequence[str],
    output_path: str | Path,
    *,
    skipped_columns: Mapping[str, str] | None = None,
    dpi: int = DEFAULT_DPI,
) -> CorrelationInsight:
    """Render a 300-DPI annotated Pearson correlation heatmap."""
    cols = list(dict.fromkeys(numeric_columns))
    if len(cols) < 2:
        raise ValueError("At least 2 non-constant numeric columns are required for correlation.")

    corr_matrix = df[cols].astype("float64").corr(method="pearson")
    strongest_pos, strongest_neg = _extract_correlation_extremes(corr_matrix)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_cols = len(cols)
    fig_size = max(5.5, min(14.0, 0.9 * n_cols + 2.2))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    try:
        matrix = corr_matrix.to_numpy(dtype=float)
        im = ax.imshow(matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Pearson r")

        ax.set_xticks(range(n_cols))
        ax.set_yticks(range(n_cols))
        ax.set_xticklabels(cols, rotation=40, ha="right")
        ax.set_yticklabels(cols)

        for i in range(n_cols):
            for j in range(n_cols):
                val = matrix[i, j]
                if math.isfinite(val):
                    text_color = "white" if abs(val) > 0.55 else "black"
                    label = f"{val:.2f}"
                else:
                    text_color = "black"
                    label = "NaN"
                ax.text(j, i, label, ha="center", va="center", color=text_color, fontsize=9)

        ax.set_title(
            "Pearson Correlation Heatmap (Numeric Features)",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)

    return CorrelationInsight(
        columns=tuple(cols),
        correlation_matrix=corr_matrix,
        strongest_positive=strongest_pos,
        strongest_negative=strongest_neg,
        skipped_columns=dict(skipped_columns or {}),
        plot_path=out_path,
    )


def _build_insights(
    distribution: DistributionInsight | None,
    breakdown: CategoryBreakdownInsight | None,
    correlation: CorrelationInsight | None,
) -> tuple[str, ...]:
    """Synthesize deterministic human-readable business insights from EDA artifacts."""
    insights: list[str] = []

    if distribution is not None:
        insights.append(
            f"Distribution of '{distribution.metric_column}': "
            f"mean={distribution.mean:,.2f} vs median={distribution.median:,.2f} "
            f"({distribution.skewness_direction}, skewness={distribution.skewness:+.2f}, n={distribution.count:,})."
        )

    if breakdown is not None:
        agg_word = "total" if breakdown.aggregation == "sum" else "average"
        insights.append(
            f"Category breakdown of '{breakdown.metric_column}' by '{breakdown.category_column}': "
            f"'{breakdown.top_category}' leads ({agg_word}={breakdown.top_value:,.2f}, "
            f"{breakdown.top_share_pct:.1f}% share of total across {breakdown.group_count} groups)."
        )

    if correlation is not None:
        if correlation.strongest_positive is not None:
            col_a, col_b, r_val = correlation.strongest_positive
            insights.append(
                f"Strongest positive correlation: '{col_a}' and '{col_b}' (r = {r_val:+.2f})."
            )
        else:
            insights.append("No positive Pearson correlations detected among evaluated numeric features.")

        if correlation.strongest_negative is not None:
            col_a, col_b, r_val = correlation.strongest_negative
            insights.append(
                f"Strongest negative correlation: '{col_a}' and '{col_b}' (r = {r_val:+.2f})."
            )
        else:
            insights.append("No negative Pearson correlations detected among evaluated numeric features.")

    return tuple(insights)


def run_eda(
    df: pd.DataFrame,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    dataset_name: str = "<DataFrame>",
    metric: str | None = None,
    category: str | None = None,
    agg: Literal["sum", "mean"] = "sum",
    correlation_columns: Sequence[str] | None = None,
    exclude_correlation_columns: Sequence[str] | None = None,
    min_category_levels: int = DEFAULT_MIN_CATEGORY_LEVELS,
    max_category_levels: int = DEFAULT_MAX_CATEGORY_LEVELS,
    dpi: int = DEFAULT_DPI,
) -> EDAReport:
    """Execute automated EDA, generate 300-DPI PNG charts, and return ``EDAReport``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    skipped_sections: dict[str, str] = {}
    generated_plots: list[Path] = []

    selected_metric = select_primary_metric(df, metric=metric)
    selected_category = select_categorical_column(
        df,
        category=category,
        min_levels=min_category_levels,
        max_levels=max_category_levels,
    )

    distribution: DistributionInsight | None = None
    if selected_metric is not None:
        distribution = generate_distribution_plot(
            df,
            selected_metric,
            out_dir / "distribution.png",
            dpi=dpi,
        )
        if distribution.plot_path is not None:
            generated_plots.append(distribution.plot_path)
    else:
        skipped_sections["distribution"] = "No suitable non-ID non-constant numeric metric column found."

    breakdown: CategoryBreakdownInsight | None = None
    if selected_category is not None and selected_metric is not None:
        valid_pairs = df[[selected_category, selected_metric]].dropna()
        if valid_pairs.empty:
            skipped_sections["categorical_breakdown"] = (
                f"No overlapping non-null rows for '{selected_category}' and '{selected_metric}'."
            )
        else:
            breakdown = generate_categorical_breakdown_plot(
                df,
                selected_category,
                selected_metric,
                out_dir / "categorical_breakdown.png",
                agg=agg,
                dpi=dpi,
            )
            if breakdown.plot_path is not None:
                generated_plots.append(breakdown.plot_path)
    else:
        reason = (
            "No categorical column with 2-15 unique levels found."
            if selected_category is None
            else "No numeric metric column available for categorical breakdown."
        )
        skipped_sections["categorical_breakdown"] = reason

    corr_cols, corr_skipped = select_correlation_columns(
        df,
        columns=correlation_columns,
        exclude_columns=exclude_correlation_columns,
    )
    correlation: CorrelationInsight | None = None
    if len(corr_cols) >= 2:
        correlation = generate_correlation_heatmap(
            df,
            corr_cols,
            out_dir / "correlation_heatmap.png",
            skipped_columns=corr_skipped,
            dpi=dpi,
        )
        if correlation.plot_path is not None:
            generated_plots.append(correlation.plot_path)
    else:
        skipped_sections["correlation"] = (
            f"Need at least 2 non-constant numeric columns for correlation; found {len(corr_cols)}."
        )

    insights = _build_insights(distribution, breakdown, correlation)

    return EDAReport(
        dataset_name=dataset_name,
        shape=df.shape,
        output_dir=out_dir,
        distribution=distribution,
        categorical_breakdown=breakdown,
        correlation=correlation,
        generated_plots=tuple(generated_plots),
        insights=insights,
        skipped_sections=skipped_sections,
    )


def run_eda_csv(
    file_path: str | Path,
    *,
    sep: str = ",",
    encoding: str | None = None,
    **eda_kwargs: Any,
) -> EDAReport:
    """Load a CSV file and run ``run_eda``."""
    df = load_dataset(file_path, sep=sep, encoding=encoding)
    return run_eda(df, dataset_name=str(Path(file_path)), **eda_kwargs)


def _format_section(title: str, body: str, *, width: int = DEFAULT_SECTION_WIDTH) -> str:
    """Format a report section with a consistent header and underline."""
    return f"{title}\n{'-' * width}\n{body}"


def format_eda_report(report: EDAReport, *, width: int = DEFAULT_SECTION_WIDTH) -> str:
    """Format an ``EDAReport`` into a clean, readable summary."""
    banner = "=" * width
    header = (
        f"{banner}\n"
        f"AUTOMATED EDA REPORT\n"
        f"Dataset: {report.dataset_name}\n"
        f"{banner}"
    )

    rows, cols = report.shape
    overview_body = (
        f"Shape            : ({rows:,}, {cols:,})\n"
        f"Output directory : {report.output_dir}\n"
        f"Plots generated  : {len(report.generated_plots)}"
    )

    insights_body = (
        "\n".join(f"  - {item}" for item in report.insights)
        if report.insights
        else "No insights generated."
    )

    plots_body = (
        "\n".join(f"  - {path}" for path in report.generated_plots)
        if report.generated_plots
        else "No plots generated."
    )

    sections = [
        header,
        _format_section("1. EDA Overview", overview_body, width=width),
        _format_section("2. Key Business Insights", insights_body, width=width),
        _format_section("3. Generated Plot Artifacts (300 DPI)", plots_body, width=width),
    ]

    if report.correlation is not None and report.correlation.skipped_columns:
        corr_skip_body = "\n".join(
            f"  - {col}: skipped ({reason})"
            for col, reason in report.correlation.skipped_columns.items()
        )
        sections.append(
            _format_section("4. Skipped Correlation Columns", corr_skip_body, width=width)
        )

    if report.skipped_sections:
        sec_skip_body = "\n".join(
            f"  - {sec}: {reason}" for sec, reason in report.skipped_sections.items()
        )
        sections.append(_format_section("5. Skipped EDA Sections", sec_skip_body, width=width))

    return "\n\n".join(sections)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the EDA engine."""
    parser = argparse.ArgumentParser(
        description="Run automated headless EDA on a CSV dataset and save 300-DPI PNG charts."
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
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory where PNG charts are saved (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--metric",
        default=None,
        help="Explicit numeric metric column for distribution and categorical plots.",
    )
    parser.add_argument(
        "--category",
        default=None,
        help="Explicit categorical column for grouped breakdown bar plot.",
    )
    parser.add_argument(
        "--agg",
        choices=("sum", "mean"),
        default="sum",
        help="Aggregation for categorical breakdown (default: sum).",
    )
    parser.add_argument(
        "--exclude-corr",
        dest="exclude_corr",
        action="append",
        default=None,
        help="Numeric column name to exclude from correlation heatmap (repeatable).",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Optional output path to save the formatted EDA text report (UTF-8).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for automated EDA execution."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        report = run_eda_csv(
            args.csv_path,
            sep=args.sep,
            encoding=args.encoding,
            output_dir=args.output_dir,
            metric=args.metric,
            category=args.category,
            agg=args.agg,
            exclude_correlation_columns=args.exclude_corr,
        )
        formatted = format_eda_report(report)
    except (FileNotFoundError, ValueError, OSError, UnicodeDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(formatted)

    if args.report_output is not None:
        try:
            args.report_output.parent.mkdir(parents=True, exist_ok=True)
            args.report_output.write_text(formatted + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Error writing report to '{args.report_output}': {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
