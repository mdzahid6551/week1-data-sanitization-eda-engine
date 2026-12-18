"""End-to-end integration tests for pipeline.py (DataSanitizationEngine)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

import pipeline as pl


class TestDataSanitizationEngine(unittest.TestCase):
    def test_end_to_end_messy_csv_sanitization_and_before_after_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_csv = tmp / "messy_orders.csv"
            cleaned_csv = tmp / "output" / "cleaned_data.csv"
            figures_dir = tmp / "output" / "figures"
            report_path = tmp / "output" / "audit_report.md"

            raw_csv.write_text(
                "order_id,order_date,segment,price,units_sold,customer_age,is_vip\n"
                "1001,2026-01-05,  Retail ,20.0,2,25,0\n"
                "1001,2026-01-05,  Retail ,20.0,2,25,0\n"
                "1002,01/15/2026,null,-999.0,3,27,1\n"
                "1003,Jan 20 2026,SMB,25.0,,28,0\n"
                "1004,2026-02-01,Enterprise,30.0,4,999999,1\n"
                "1005,2026-02-10,Enterprise,35.0,5,32,0\n"
                "1006,2026-02-15,Retail,40.0,6,34,0\n"
                "1007,2026-03-01,NONE,45.0,7,36,1\n"
                "1008,2026-03-10,Enterprise,1200.0,8,38,1\n",
                encoding="utf-8",
            )

            config = pl.PipelineConfig(
                raw_csv_path=raw_csv,
                cleaned_csv_path=cleaned_csv,
                figures_dir=figures_dir,
                report_output_path=report_path,
                domain_bounds={"price": (0, None), "customer_age": (0, 120)},
                exclude_outlier_cols=["order_id"],
                iqr_multiplier=1.5,
                dpi=300,
            )

            result = pl.DataSanitizationEngine(config).run()

            # Before profile shows raw data issues
            self.assertEqual(result.raw_profile.shape, (9, 7))
            self.assertEqual(result.raw_profile.duplicate_rows, 1)
            self.assertGreater(result.raw_profile.total_missing_cells, 0)

            # After profile proves zero nulls, zero duplicates, and bounded numeric ranges
            self.assertEqual(result.sanitized_profile.shape, (8, 7))
            self.assertEqual(result.sanitized_profile.duplicate_rows, 0)
            self.assertEqual(result.sanitized_profile.total_missing_cells, 0)
            self.assertGreaterEqual(float(result.sanitized_df["price"].min()), 0.0)
            self.assertLess(float(result.sanitized_df["price"].max()), 1200.0)
            self.assertGreaterEqual(float(result.sanitized_df["customer_age"].min()), 0.0)
            self.assertLessEqual(float(result.sanitized_df["customer_age"].max()), 120.0)
            self.assertEqual(set(result.sanitized_df["is_vip"].unique()), {0, 1})
            self.assertTrue(pd.api.types.is_datetime64_any_dtype(result.sanitized_df["order_date"].dtype))

            # Sanitized CSV exported cleanly without index column
            self.assertTrue(cleaned_csv.exists())
            exported_df = pd.read_csv(cleaned_csv)
            self.assertEqual(list(exported_df.columns), list(result.sanitized_df.columns))
            self.assertNotIn("Unnamed: 0", exported_df.columns)
            self.assertEqual(exported_df.shape, (8, 7))
            self.assertFalse(exported_df.isna().any().any())
            self.assertEqual(int(exported_df.duplicated().sum()), 0)

            # All 3 PNG charts created at 300 DPI with zero leaked figures
            self.assertEqual(len(result.generated_plots), 3)
            expected_names = {
                "distribution.png",
                "categorical_breakdown.png",
                "correlation_heatmap.png",
            }
            self.assertEqual({p.name for p in result.generated_plots}, expected_names)
            for plot_path in result.generated_plots:
                self.assertTrue(plot_path.exists())
                with Image.open(plot_path) as img:
                    self.assertEqual(img.format, "PNG")
                    dpi = img.info.get("dpi")
                    self.assertIsNotNone(dpi)
                    self.assertAlmostEqual(dpi[0], 300.0, delta=1.0)
            self.assertEqual(plt.get_fignums(), [])

            # Combined Markdown audit report written & contains all 5 stages + comparison tables
            self.assertTrue(report_path.exists())
            report_text = report_path.read_text(encoding="utf-8")
            self.assertEqual(report_text.strip(), result.combined_report.strip())
            self.assertIn("### Dataset Health Comparison (Before vs. After)", report_text)
            self.assertIn("### Numeric Range Comparison (Min / Max)", report_text)
            self.assertIn("## Stage 1: Raw Data Profile (Before)", report_text)
            self.assertIn("## Stage 2: Data Cleaning Audit", report_text)
            self.assertIn("## Stage 3: Outlier Mitigation Audit", report_text)
            self.assertIn("## Stage 4: Post-Sanitization Data Profile (After)", report_text)
            self.assertIn("## Stage 5: Automated EDA Summary", report_text)

    def test_run_on_dataframe_is_pure_and_respects_overrides(self) -> None:
        raw_df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 6],
                "price": [10.0, 12.0, 14.0, 16.0, 18.0, 500.0],
                "units": [1, 2, 3, 4, 5, 6],
                "region": ["North", "North", "South", "South", "East", "East"],
            }
        )
        snapshot = raw_df.copy(deep=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config = pl.PipelineConfig(
                cleaned_csv_path=tmp / "cleaned.csv",
                figures_dir=tmp / "figs",
                report_output_path=None,
                exclude_outlier_cols=["id"],
                metric_col="units",
                category_col="region",
                agg="mean",
            )
            result = pl.DataSanitizationEngine(config).run_on_dataframe(raw_df, dataset_name="in_memory")

            pd.testing.assert_frame_equal(raw_df, snapshot)
            self.assertIsNone(result.report_output_path)
            self.assertIsNotNone(result.eda_report.distribution)
            self.assertEqual(result.eda_report.distribution.metric_column, "units")
            self.assertIsNotNone(result.eda_report.categorical_breakdown)
            self.assertEqual(result.eda_report.categorical_breakdown.category_column, "region")
            self.assertEqual(result.eda_report.categorical_breakdown.aggregation, "mean")

    def test_pipeline_cli_execution_and_missing_file_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_csv = tmp / "input.csv"
            cleaned_csv = tmp / "cleaned.csv"
            figures_dir = tmp / "figs"
            report_path = tmp / "report.md"

            raw_csv.write_text(
                "row_id,price,units,segment\n"
                "1,10.0,2,Retail\n"
                "2,-50.0,3,Retail\n"
                "3,20.0,4,SMB\n"
                "4,25.0,5,Enterprise\n"
                "5,30.0,6,Enterprise\n"
                "6,400.0,7,Enterprise\n",
                encoding="utf-8",
            )

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                code = pl.main(
                    [
                        str(raw_csv),
                        "-o",
                        str(cleaned_csv),
                        "--figures-dir",
                        str(figures_dir),
                        "--report-output",
                        str(report_path),
                        "--bound",
                        "price=0:",
                        "--exclude-outlier-col",
                        "row_id",
                        "--metric",
                        "price",
                        "--category",
                        "segment",
                    ]
                )

            self.assertEqual(code, 0)
            self.assertEqual(stderr_buf.getvalue(), "")
            self.assertTrue(cleaned_csv.exists())
            self.assertTrue(report_path.exists())
            self.assertTrue((figures_dir / "distribution.png").exists())
            self.assertIn("# Data Sanitization & EDA Audit Report", stdout_buf.getvalue())

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            err_code = pl.main(["missing_pipeline_csv_999.csv"])
        self.assertEqual(err_code, 1)
        self.assertIn("Dataset file not found", stderr_buf.getvalue())

    def test_ecommerce_pipeline_with_case_invalid_date_and_derived_revenue(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_csv = tmp / "messy_ecom.csv"
            cleaned_csv = tmp / "cleaned_ecom.csv"
            figures_dir = tmp / "figs"
            report_path = tmp / "report.md"

            raw_csv.write_text(
                "Order_ID,Order_Date,Customer_Name,Category,Region,Payment_Mode,Units_Sold,Unit_Price,Revenue,Customer_Age\n"
                "ORD-1001,2026-01-05,  rohan sharma ,electronics,North,UPI,2,15000,30000,28\n"
                "ORD-1002,2026-01-06,PRIYA VERMA,Electronics ,south,Card,1,22000,22000,34\n"
                "ORD-1003,2026-01-07,amit kumar,FURNITURE,East,upi,3,8000,24000,41\n"
                "ORD-1004,invalid_date,Vikram Singh,Electronics,North,Card,1,45000,45000,-5\n"
                "ORD-1005,2026-01-08,none,Clothing,South,UPI,4,1200,4800,29\n"
                "ORD-1006,2026-01-09,Anjali Roy,furniture ,east,NULL,2,12500,25000,999\n"
                "ORD-1007,2026-01-10,  kavita joshi,ELECTRONICS,north,UPI,1,18000,,31\n"
                "ORD-1001,2026-01-05,  rohan sharma ,electronics,North,UPI,2,15000,30000,28\n",
                encoding="utf-8",
            )

            config = pl.PipelineConfig(
                raw_csv_path=raw_csv,
                cleaned_csv_path=cleaned_csv,
                figures_dir=figures_dir,
                report_output_path=report_path,
                domain_bounds={
                    "Units_Sold": (0, None),
                    "Unit_Price": (0, None),
                    "Revenue": (0, None),
                    "Customer_Age": (0, 120),
                },
                exclude_outlier_cols=["Order_ID"],
            )

            result = pl.DataSanitizationEngine(config).run()

            self.assertEqual(result.cleaning_report.duplicates_dropped, 1)
            self.assertEqual(result.cleaning_report.derived_columns["Revenue"].filled_count, 1)
            self.assertEqual(result.cleaning_report.dates_handled["Order_Date"].affected_count, 1)
            self.assertEqual(result.sanitized_profile.total_missing_cells, 0)
            self.assertEqual(result.sanitized_profile.duplicate_rows, 0)
            self.assertEqual(
                set(result.sanitized_df["Category"].unique()),
                {"Electronics", "Furniture", "Clothing"},
            )
            self.assertEqual(
                set(result.sanitized_df["Region"].unique()),
                {"North", "South", "East"},
            )
            self.assertEqual(
                set(result.sanitized_df["Payment_Mode"].unique()),
                {"UPI", "Card"},
            )
            self.assertIn("Case Normalization", result.combined_report)
            self.assertIn("Missing Date Handling", result.combined_report)
            self.assertIn("Derived Arithmetic Columns", result.combined_report)


if __name__ == "__main__":
    unittest.main()
