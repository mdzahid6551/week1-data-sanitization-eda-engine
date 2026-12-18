"""Unit tests for eda_engine.py."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import data_cleaner as dc
import eda_engine as eda
import outlier_handler as oh


class TestFeatureSelection(unittest.TestCase):
    def test_id_column_detection_avoids_false_positives(self) -> None:
        df = pd.DataFrame(
            {
                "order_id": list(range(1001, 1026)),
                "customerId": [f"C-{i}" for i in range(25)],
                "seq_no": list(range(1, 26)),
                "amount_paid": [10.0 + (i % 5) for i in range(25)],
                "valid_score": [50 + (i % 7) for i in range(25)],
                "liquid_vol": [1.5 + 0.1 * (i % 4) for i in range(25)],
            }
        )

        self.assertTrue(eda.is_id_like_column(df, "order_id"))
        self.assertTrue(eda.is_id_like_column(df, "customerId"))
        self.assertTrue(eda.is_id_like_column(df, "seq_no"))
        self.assertFalse(eda.is_id_like_column(df, "amount_paid"))
        self.assertFalse(eda.is_id_like_column(df, "valid_score"))
        self.assertFalse(eda.is_id_like_column(df, "liquid_vol"))

    def test_select_primary_metric_skips_ids_and_binary_and_picks_highest_variance(self) -> None:
        df = pd.DataFrame(
            {
                "order_id": [100000, 200000, 300000, 400000, 500000],  # huge variance, but ID
                "is_vip": [0, 1, 0, 1, 0],  # binary
                "const": [5.0, 5.0, 5.0, 5.0, 5.0],  # zero variance
                "discount_pct": [0.05, 0.10, 0.15, 0.10, 0.20],
                "revenue": [100.0, 250.0, 400.0, 150.0, 900.0],
            }
        )

        self.assertEqual(eda.select_primary_metric(df), "revenue")
        self.assertEqual(eda.select_primary_metric(df, metric="discount_pct"), "discount_pct")

        with self.assertRaises(ValueError):
            eda.select_primary_metric(df, metric="does_not_exist")

    def test_select_categorical_column_respects_cardinality_bounds(self) -> None:
        df = pd.DataFrame(
            {
                "order_id": [f"ORD-{i}" for i in range(20)],
                "high_card_notes": [f"note-{i}" for i in range(20)],  # 20 levels > 15
                "single_level": ["all_same"] * 20,  # 1 level < 2
                "region": (["North", "South", "East", "West"] * 5),  # 4 levels
            }
        )

        self.assertEqual(eda.select_categorical_column(df), "region")
        self.assertEqual(
            eda.select_categorical_column(df, category="high_card_notes"),
            "high_card_notes",
        )

    def test_select_correlation_columns_filters_bool_ids_and_zero_variance(self) -> None:
        df = pd.DataFrame(
            {
                "order_id": [1, 2, 3, 4, 5],
                "is_active": [True, False, True, True, False],
                "constant_metric": [42.0, 42.0, 42.0, 42.0, 42.0],
                "price": [10.0, 20.0, 30.0, 40.0, 50.0],
                "units": [50, 40, 30, 20, 10],
                "revenue": [500.0, 800.0, 900.0, 800.0, 500.0],
            }
        )

        cols, skipped = eda.select_correlation_columns(df)
        self.assertEqual(cols, ["price", "units", "revenue"])
        self.assertEqual(skipped["order_id"], "id_like")
        self.assertEqual(skipped["is_active"], "boolean_dtype")
        self.assertEqual(skipped["constant_metric"], "zero_variance")


class TestEDAPlotsAndInsights(unittest.TestCase):
    def test_headless_backend_and_zero_figure_leaks_across_25_runs(self) -> None:
        self.assertEqual(matplotlib.get_backend().lower(), "agg")

        df = pd.DataFrame(
            {
                "revenue": [100.0, 120.0, 130.0, 150.0, 400.0, 600.0],
                "units": [1, 2, 3, 4, 5, 6],
                "cost": [60.0, 55.0, 50.0, 45.0, 40.0, 35.0],
                "segment": ["Retail", "SMB", "Enterprise", "Retail", "Enterprise", "Enterprise"],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(9):
                # 9 * 3 = 27 figures opened & closed in one process under -W error
                report = eda.run_eda(df, output_dir=Path(tmpdir) / f"run_{i}")
                self.assertEqual(len(report.generated_plots), 3)
                self.assertEqual(plt.get_fignums(), [])

    def test_run_eda_creates_300dpi_pngs_and_deterministic_insights(self) -> None:
        df = pd.DataFrame(
            {
                "order_id": list(range(1, 13)),
                "is_promo": [True, False] * 6,
                "constant_col": [10.0] * 12,
                "revenue": [100.0, 110.0, 115.0, 120.0, 130.0, 140.0, 150.0, 160.0, 220.0, 350.0, 500.0, 800.0],
                "units": [2, 3, 3, 4, 4, 5, 5, 6, 8, 11, 15, 22],
                "discount_pct": [0.30, 0.28, 0.27, 0.25, 0.24, 0.22, 0.20, 0.18, 0.15, 0.10, 0.05, 0.02],
                "segment": [
                    "SMB", "SMB", "Retail", "Retail", "SMB", "Retail",
                    "Retail", "Enterprise", "Enterprise", "Enterprise", "Enterprise", "Enterprise",
                ],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            report = eda.run_eda(df, output_dir=tmpdir, dataset_name="orders.csv")

            self.assertEqual(len(report.generated_plots), 3)
            for plot_path in report.generated_plots:
                self.assertTrue(plot_path.exists())
                with Image.open(plot_path) as img:
                    self.assertEqual(img.format, "PNG")
                    dpi = img.info.get("dpi")
                    self.assertIsNotNone(dpi)
                    self.assertAlmostEqual(dpi[0], 300.0, delta=1.0)
                    self.assertAlmostEqual(dpi[1], 300.0, delta=1.0)

            self.assertIsNotNone(report.distribution)
            self.assertEqual(report.distribution.metric_column, "revenue")
            self.assertEqual(report.distribution.skewness_direction, "right-skewed (positive)")

            self.assertIsNotNone(report.categorical_breakdown)
            self.assertEqual(report.categorical_breakdown.category_column, "segment")
            self.assertEqual(report.categorical_breakdown.top_category, "Enterprise")
            self.assertGreater(report.categorical_breakdown.top_share_pct, 50.0)

            self.assertIsNotNone(report.correlation)
            self.assertFalse(report.correlation.correlation_matrix.isna().any().any())
            self.assertIsNotNone(report.correlation.strongest_positive)
            self.assertIsNotNone(report.correlation.strongest_negative)
            self.assertGreater(report.correlation.strongest_positive[2], 0.9)
            self.assertLess(report.correlation.strongest_negative[2], -0.8)

            joined_insights = "\n".join(report.insights)
            self.assertIn("right-skewed", joined_insights)
            self.assertIn("'Enterprise' leads", joined_insights)
            self.assertIn("Strongest positive correlation", joined_insights)
            self.assertIn("Strongest negative correlation", joined_insights)

    def test_graceful_handling_when_sections_unavailable_or_nullable_ints(self) -> None:
        # Constant/single-column categorical-only dataset
        df_cat = pd.DataFrame({"region": ["North", "South", "East"]})
        with tempfile.TemporaryDirectory() as tmpdir:
            report = eda.run_eda(df_cat, output_dir=tmpdir)
            self.assertIsNone(report.distribution)
            self.assertIsNone(report.categorical_breakdown)
            self.assertIsNone(report.correlation)
            self.assertEqual(len(report.generated_plots), 0)
            self.assertIn("distribution", report.skipped_sections)
            self.assertIn("categorical_breakdown", report.skipped_sections)
            self.assertIn("correlation", report.skipped_sections)

        # Nullable Int64 / Float64 metrics
        df_nullable = pd.DataFrame(
            {
                "qty": pd.Series([10, 20, pd.NA, 40, 80], dtype="Int64"),
                "spend": pd.Series([100.0, 210.0, 300.0, pd.NA, 820.0], dtype="Float64"),
                "tier": ["Silver", "Gold", "Gold", "Bronze", "Gold"],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            report_n = eda.run_eda(df_nullable, output_dir=tmpdir, agg="mean")
            self.assertEqual(len(report_n.generated_plots), 3)
            self.assertIsNotNone(report_n.categorical_breakdown)
            self.assertEqual(report_n.categorical_breakdown.aggregation, "mean")


class TestEndToEndPipelineAndCLI(unittest.TestCase):
    def test_full_pipeline_clean_outliers_eda_and_cli(self) -> None:
        raw_df = pd.DataFrame(
            {
                "order_id": [1, 1, 2, 3, 4, 5, 6, 7],
                "price": [10.0, 10.0, -999.0, 25.0, 40.0, 60.0, np.nan, 9999.0],
                "units": [1, 1, 2, 3, 4, 5, 6, 7],
                "segment": ["Retail", "Retail", "null", "SMB", "Enterprise", "Enterprise", "SMB", "Enterprise"],
            }
        )

        cleaned_df, _ = dc.clean_data(raw_df, auto_parse_dates=False)
        sanitized_df, _ = oh.handle_outliers(
            cleaned_df,
            domain_bounds={"price": (0, 500)},
            exclude_iqr_columns=["order_id"],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sanitized.csv"
            out_dir = Path(tmpdir) / "plots"
            report_path = Path(tmpdir) / "eda_report.txt"
            sanitized_df.to_csv(csv_path, index=False)

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                exit_code = eda.main(
                    [
                        str(csv_path),
                        "-o",
                        str(out_dir),
                        "--metric",
                        "price",
                        "--category",
                        "segment",
                        "--report-output",
                        str(report_path),
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(stderr_buf.getvalue(), "")
            self.assertTrue((out_dir / "distribution.png").exists())
            self.assertTrue((out_dir / "categorical_breakdown.png").exists())
            self.assertTrue((out_dir / "correlation_heatmap.png").exists())
            self.assertTrue(report_path.exists())
            self.assertIn("AUTOMATED EDA REPORT", report_path.read_text(encoding="utf-8"))

    def test_cli_missing_file_returns_nonzero(self) -> None:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            code = eda.main(["nonexistent_eda_input_123.csv"])
        self.assertEqual(code, 1)
        self.assertIn("Dataset file not found", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
