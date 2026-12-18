"""Unit tests for outlier_handler.py."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import data_cleaner as dc
import outlier_handler as oh


class TestDomainBounds(unittest.TestCase):
    def test_clip_domain_bounds_is_pure_and_clips_sentinels(self) -> None:
        raw_df = pd.DataFrame(
            {
                "price": [-999.0, 10.0, 20.0, 30.0, 40.0, 50.0],
                "units_sold": pd.Series([-5, 2, pd.NA, 8, 12, 15], dtype="Int64"),
                "customer_age": [-1, 25, 35, 45, 999999, 60],
            }
        )
        snapshot = raw_df.copy(deep=True)

        clipped_df, audits = oh.clip_domain_bounds(
            raw_df,
            {
                "price": (0, None),
                "units_sold": oh.DomainBound(lower=0),
                "customer_age": (0, 120),
            },
        )

        pd.testing.assert_frame_equal(raw_df, snapshot)
        self.assertEqual(clipped_df.loc[0, "price"], 0.0)
        self.assertEqual(int(clipped_df.loc[0, "units_sold"]), 0)
        self.assertTrue(pd.isna(clipped_df.loc[2, "units_sold"]))
        self.assertEqual(str(clipped_df["units_sold"].dtype), "Int64")
        self.assertEqual(int(clipped_df.loc[0, "customer_age"]), 0)
        self.assertEqual(int(clipped_df.loc[4, "customer_age"]), 120)

        self.assertEqual(audits["price"].clipped_low_count, 1)
        self.assertEqual(audits["price"].clipped_high_count, 0)
        self.assertEqual(audits["customer_age"].clipped_low_count, 1)
        self.assertEqual(audits["customer_age"].clipped_high_count, 1)

    def test_domain_bound_validation_and_missing_column_handling(self) -> None:
        df = pd.DataFrame({"price": [10.0, 20.0], "label": ["a", "b"]})

        with self.assertRaises(ValueError):
            oh.clip_domain_bounds(df, {"missing_col": (0, 10)})

        # ignore_missing_columns=True skips missing columns cleanly
        unchanged, audits = oh.clip_domain_bounds(
            df,
            {"missing_col": (0, 10)},
            ignore_missing_columns=True,
        )
        pd.testing.assert_frame_equal(unchanged, df)
        self.assertEqual(audits, {})

        with self.assertRaises(ValueError):
            oh.clip_domain_bounds(df, {"label": (0, 10)})

        with self.assertRaises(ValueError):
            oh.clip_domain_bounds(df, {"price": (100, 10)})


class TestIQROutliersAndNullableDtypes(unittest.TestCase):
    def test_domain_bounds_applied_before_quantiles_prevents_sentinel_distortion(self) -> None:
        # Without clipping 999999 first, Q3/IQR blow up and miss genuine statistical outliers;
        # wait: with 8 values [10, 11, 12, 13, 14, 15, 16, 999999]:
        # Clipping [0, 120] first clamps 999999 -> 120, keeping Q1=11.75, Q3=15.25, IQR=3.5,
        # upper_fence = 15.25 + 1.5*3.5 = 20.5, so 120 is capped down to 20.5!
        # Without domain bounds, Q1, Q3 depend on 999999; with two sentinels [-999, 999999] on 4 rows,
        # IQR would explode completely. Let's verify exact quantile computation after domain clipping!
        df = pd.DataFrame(
            {
                "customer_age": [-999, 22, 24, 25, 26, 28, 30, 999999],
            }
        )
        # After domain clip [0, 120] -> [0, 22, 24, 25, 26, 28, 30, 120]:
        # Q1 = 23.5, Q3 = 28.5, IQR = 5.0 -> fences [16.0, 36.0]
        # 0 gets capped up to 16.0 and 120 gets capped down to 36.0!
        result_df, report = oh.handle_outliers(
            df,
            domain_bounds={"customer_age": (0, 120)},
            k=1.5,
        )

        dom = report.domain_clips["customer_age"]
        self.assertEqual(dom.clipped_low_count, 1)
        self.assertEqual(dom.clipped_high_count, 1)

        iqr_audit = report.iqr_caps["customer_age"]
        self.assertAlmostEqual(iqr_audit.q1, 23.5)
        self.assertAlmostEqual(iqr_audit.q3, 28.5)
        self.assertAlmostEqual(iqr_audit.iqr, 5.0)
        self.assertAlmostEqual(iqr_audit.lower_fence, 16.0)
        self.assertAlmostEqual(iqr_audit.upper_fence, 36.0)
        self.assertEqual(iqr_audit.capped_low_count, 1)
        self.assertEqual(iqr_audit.capped_high_count, 1)
        self.assertAlmostEqual(float(result_df["customer_age"].min()), 16.0)
        self.assertAlmostEqual(float(result_df["customer_age"].max()), 36.0)

    def test_cap_iqr_skips_binary_and_zero_iqr_and_all_missing(self) -> None:
        df = pd.DataFrame(
            {
                "binary_int": [0, 0, 0, 1, 0, 0],
                "binary_nullable": pd.Series([0, 1, pd.NA, 0, 1, 0], dtype="Int64"),
                "binary_float": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                "sparse_zero_iqr": [0, 0, 0, 0, 0, 50],  # Q1=0, Q3=0 -> IQR=0
                "all_na": [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                "bool_col": [True, False, True, True, False, True],
                "metric": [10.0, 11.0, 12.0, 13.0, 14.0, 100.0],
                "row_id": [1, 2, 3, 4, 5, 6],
            }
        )
        snapshot = df.copy(deep=True)

        result_df, audits, skipped = oh.cap_iqr_outliers(
            df,
            exclude_columns=["row_id"],
        )

        pd.testing.assert_frame_equal(df, snapshot)
        self.assertEqual(skipped["binary_int"], "binary_or_boolean_like")
        self.assertEqual(skipped["binary_nullable"], "binary_or_boolean_like")
        self.assertEqual(skipped["binary_float"], "binary_or_boolean_like")
        self.assertEqual(skipped["sparse_zero_iqr"], "zero_iqr")
        self.assertEqual(skipped["all_na"], "all_missing")
        self.assertEqual(skipped["row_id"], "excluded")

        # Binary, zero-IQR, and excluded columns must remain completely unmodified
        pd.testing.assert_series_equal(result_df["binary_int"], df["binary_int"])
        pd.testing.assert_series_equal(result_df["sparse_zero_iqr"], df["sparse_zero_iqr"])
        pd.testing.assert_series_equal(result_df["row_id"], df["row_id"])

        self.assertIn("metric", audits)
        self.assertEqual(audits["metric"].capped_high_count, 1)
        self.assertLess(float(result_df["metric"].max()), 100.0)

    def test_nullable_int64_promoted_to_float64_on_fractional_fence(self) -> None:
        # Series [10, 12, 13, 15, 17, 100, <NA>]:
        # Non-null sorted: [10, 12, 13, 15, 17, 100]
        # Q1 = 12.25, Q3 = 16.5, IQR = 4.25 -> upper_fence = 16.5 + 1.5 * 4.25 = 22.875 (fractional!)
        df = pd.DataFrame(
            {
                "nullable_units": pd.Series([10, 12, 13, 15, 17, 100, pd.NA], dtype="Int64"),
                "untouched_int64": pd.Series([10, 11, 12, 13, 14, pd.NA, 15], dtype="Int64"),
            }
        )

        result_df, audits, _ = oh.cap_iqr_outliers(df, k=1.5)

        unit_audit = audits["nullable_units"]
        self.assertAlmostEqual(unit_audit.upper_fence, 22.875)
        self.assertEqual(unit_audit.capped_high_count, 1)
        self.assertTrue(unit_audit.cast_to_float)
        self.assertEqual(str(result_df["nullable_units"].dtype), "Float64")
        self.assertAlmostEqual(float(result_df.loc[5, "nullable_units"]), 22.875)
        self.assertTrue(pd.isna(result_df.loc[6, "nullable_units"]))

        # untouched_int64 had no values outside fences -> keeps Int64 dtype
        self.assertFalse(audits["untouched_int64"].cast_to_float)
        self.assertEqual(str(result_df["untouched_int64"].dtype), "Int64")

    def test_nullable_int64_domain_clip_with_fractional_bound_promotes_to_float64(self) -> None:
        df = pd.DataFrame({"qty": pd.Series([1, 10, 50, pd.NA], dtype="Int64")})
        clipped_df, audits = oh.clip_domain_bounds(df, {"qty": (0, 42.75)})

        self.assertTrue(audits["qty"].cast_to_float)
        self.assertEqual(str(clipped_df["qty"].dtype), "Float64")
        self.assertAlmostEqual(float(clipped_df.loc[2, "qty"]), 42.75)
        self.assertTrue(pd.isna(clipped_df.loc[3, "qty"]))


class TestPipelineIntegrationAndCLI(unittest.TestCase):
    def test_pipeline_clean_data_then_handle_outliers_and_report(self) -> None:
        raw_df = pd.DataFrame(
            {
                "customer_id": [1, 1, 2, 3, 4, 5, 6, 7],
                "price": [10.0, 10.0, -999.0, 12.0, 14.0, 15.0, np.nan, 500.0],
                "is_vip": [0, 0, 1, 0, 0, 1, 0, 0],
                "segment": ["Retail", "Retail", "null", "SMB", "Retail", "SMB", "Retail", "Retail"],
            }
        )
        raw_snapshot = raw_df.copy(deep=True)

        cleaned_df, _ = dc.clean_data(raw_df, auto_parse_dates=False)
        cleaned_snapshot = cleaned_df.copy(deep=True)

        final_df, outlier_report = oh.handle_outliers(
            cleaned_df,
            domain_bounds={"price": (0, None)},
            exclude_iqr_columns=["customer_id"],
            dataset_name="sales.csv",
        )

        pd.testing.assert_frame_equal(raw_df, raw_snapshot)
        pd.testing.assert_frame_equal(cleaned_df, cleaned_snapshot)

        self.assertGreaterEqual(float(final_df["price"].min()), 0.0)
        self.assertLess(float(final_df["price"].max()), 500.0)
        self.assertEqual(outlier_report.skipped_columns["is_vip"], "binary_or_boolean_like")
        self.assertEqual(outlier_report.skipped_columns["customer_id"], "excluded")

        report_text = oh.format_outlier_report(outlier_report)
        self.assertIn("OUTLIER HANDLING AUDIT REPORT", report_text)
        self.assertIn("price [0, +inf]: clipped 1", report_text)
        self.assertIn("is_vip: skipped (binary_or_boolean_like)", report_text)

    def test_cli_main_end_to_end_and_error_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_csv = Path(tmpdir) / "cleaned.csv"
            out_csv = Path(tmpdir) / "final.csv"
            out_report = Path(tmpdir) / "outlier_report.txt"

            in_csv.write_text(
                "row_id,price,age,flag\n"
                "1,10.0,25,0\n"
                "2,12.0,26,1\n"
                "3,-999.0,27,0\n"
                "4,14.0,28,0\n"
                "5,15.0,29,1\n"
                "6,250.0,999999,0\n",
                encoding="utf-8",
            )

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                code = oh.main(
                    [
                        str(in_csv),
                        "--bound",
                        "price=0:",
                        "--bound",
                        "age=0:120",
                        "--exclude-col",
                        "row_id",
                        "-o",
                        str(out_csv),
                        "--report-output",
                        str(out_report),
                    ]
                )

            self.assertEqual(code, 0)
            self.assertEqual(stderr_buf.getvalue(), "")
            self.assertTrue(out_csv.exists())
            self.assertTrue(out_report.exists())

            final_disk = pd.read_csv(out_csv)
            self.assertGreaterEqual(float(final_disk["price"].min()), 0.0)
            self.assertLess(float(final_disk["price"].max()), 250.0)
            self.assertLess(float(final_disk["age"].max()), 120.0)
            self.assertIn("OUTLIER HANDLING AUDIT REPORT", out_report.read_text(encoding="utf-8"))

        # Missing CSV returns exit code 1
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            code = oh.main(["missing_outlier_input_123.csv"])
        self.assertEqual(code, 1)
        self.assertIn("Dataset file not found", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
