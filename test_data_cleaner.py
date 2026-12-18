"""Unit tests for data_cleaner.py."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import data_cleaner as dc


class TestPureAndModularSteps(unittest.TestCase):
    def test_clean_data_does_not_mutate_input_dataframe(self) -> None:
        raw_df = pd.DataFrame(
            {
                "id": [1, 1, 2, 3],
                "age": [20.0, 20.0, np.nan, 40.0],
                "city": ["  NY ", "  NY ", "null", "SF"],
                "joined": ["2026-01-01", "2026-01-01", "2026-02-15", "None"],
            }
        )
        snapshot = raw_df.copy(deep=True)

        cleaned_df, report = dc.clean_data(raw_df)

        pd.testing.assert_frame_equal(raw_df, snapshot)
        self.assertIsNot(cleaned_df, raw_df)
        self.assertEqual(report.initial_shape, (4, 4))
        self.assertEqual(report.final_shape, (3, 4))

    def test_placeholder_normalization_before_mode_across_dtypes(self) -> None:
        # "null" / "" appear 3 times, whereas "Retail" appears 2 times:
        # normalizing placeholders first ensures "Retail" becomes the mode, not "null".
        df = pd.DataFrame(
            {
                "segment": ["null", "  ", "NONE", "Retail", "Retail", "SMB"],
                "obj_col": pd.Series(["x", "NaN", "x", None, "null", "y"], dtype=object),
                "tier": pd.Categorical(
                    [" high ", "null", "low", "", " high ", "medium"],
                    categories=["low", "medium", " high ", "null", ""],
                    ordered=True,
                ),
            }
        )

        cleaned_df, report = dc.clean_data(df, auto_parse_dates=False, remove_duplicates=False)

        self.assertEqual(report.placeholders_normalized["segment"], 3)
        self.assertEqual(report.placeholders_normalized["obj_col"], 2)
        self.assertEqual(report.placeholders_normalized["tier"], 2)

        self.assertEqual(report.imputed_categorical["segment"].mode_value, "Retail")
        self.assertFalse(cleaned_df["segment"].isna().any())
        self.assertEqual(cleaned_df.loc[0, "segment"], "Retail")

        self.assertEqual(report.imputed_categorical["obj_col"].mode_value, "x")
        self.assertFalse(cleaned_df["obj_col"].isna().any())

        self.assertTrue(isinstance(cleaned_df["tier"].dtype, pd.CategoricalDtype))
        self.assertTrue(cleaned_df["tier"].cat.ordered)
        self.assertEqual(list(cleaned_df["tier"].cat.categories), ["low", "medium", "high"])
        self.assertEqual(report.imputed_categorical["tier"].mode_value, "high")

    def test_categorical_selection_excludes_bool_and_boolean(self) -> None:
        df = pd.DataFrame(
            {
                "num": [1, 2],
                "flag": [True, False],
                "nullable_flag": pd.Series([True, pd.NA], dtype="boolean"),
                "dt": pd.to_datetime(["2026-01-01", "2026-01-02"]),
                "td": pd.to_timedelta(["1 days", "2 days"]),
                "label": ["a", "b"],
            }
        )
        self.assertEqual(dc.get_categorical_columns(df), ["label"])

    def test_date_parsing_auto_detect_and_false_positive_guards(self) -> None:
        df = pd.DataFrame(
            {
                "signup_date": ["2026-01-01", "01/15/2026", "Jan 20, 2026", "null"],
                "year_text": ["2024", "2025", "2026", "2026"],
                "month_name": ["May", "June", "July", "May"],
                "version": ["1.2.3", "1.2.4", "2.0.0", "2.0.1"],
            }
        )

        cleaned_df, report = dc.clean_data(df, remove_duplicates=False)

        self.assertIn("signup_date", report.parsed_dates)
        self.assertEqual(report.parsed_dates["signup_date"].valid_count, 3)
        self.assertEqual(report.parsed_dates["signup_date"].coerced_nat_count, 0)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(cleaned_df["signup_date"].dtype))

        # Guards must keep non-date text columns intact as categorical/string columns
        for col in ("year_text", "month_name", "version"):
            self.assertNotIn(col, report.parsed_dates)
            self.assertFalse(pd.api.types.is_datetime64_any_dtype(cleaned_df[col].dtype))

    def test_explicit_date_columns_mixed_tz_and_invalid_column_error(self) -> None:
        df = pd.DataFrame(
            {
                "ts": ["2026-01-01T10:00:00Z", "2026-01-02T12:00:00+02:00", "bad-ts"],
            }
        )
        cleaned_df, audit = dc.parse_date_columns(df, date_columns=["ts"])
        self.assertEqual(audit["ts"].valid_count, 2)
        self.assertEqual(audit["ts"].coerced_nat_count, 1)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(cleaned_df["ts"].dtype))

        with self.assertRaises(ValueError):
            dc.parse_date_columns(df, date_columns=["nonexistent_col"])

    def test_duplicates_dropped_before_median_and_mode_imputation(self) -> None:
        # Duplicate row (score=100, dept="Sales") repeated 4 times would distort median/mode
        # if not removed before imputation.
        df = pd.DataFrame(
            {
                "score": [10.0, 20.0, 30.0, np.nan, 100.0, 100.0, 100.0, 100.0],
                "dept": ["Eng", "Eng", "HR", None, "Sales", "Sales", "Sales", "Sales"],
            }
        )

        cleaned_df, report = dc.clean_data(df, auto_parse_dates=False)

        # Deduplicated rows for score=[10, 20, 30, NaN, 100] -> non-null sorted [10, 20, 30, 100] -> median 25.0
        # Deduplicated rows for dept=["Eng", "Eng", "HR", None, "Sales"] -> mode "Eng"
        self.assertEqual(report.duplicates_dropped, 3)
        self.assertEqual(report.final_shape, (5, 2))
        self.assertAlmostEqual(report.imputed_numeric["score"].median_value, 25.0)
        self.assertEqual(report.imputed_categorical["dept"].mode_value, "Eng")
        self.assertEqual(list(cleaned_df.index), [0, 1, 2, 3, 4])

    def test_nullable_int64_median_imputation_whole_and_fractional(self) -> None:
        df = pd.DataFrame(
            {
                "whole_med": pd.Series([1, 2, pd.NA, 4, 10], dtype="Int64"),
                "frac_med": pd.Series([1, 2, pd.NA, 5, 6], dtype="Int64"),
            }
        )

        cleaned_df, report = dc.clean_data(df, auto_parse_dates=False, remove_duplicates=False)

        self.assertEqual(str(cleaned_df["whole_med"].dtype), "Int64")
        self.assertFalse(report.imputed_numeric["whole_med"].cast_to_float)
        self.assertEqual(int(cleaned_df.loc[2, "whole_med"]), 3)

        self.assertEqual(str(cleaned_df["frac_med"].dtype), "Float64")
        self.assertTrue(report.imputed_numeric["frac_med"].cast_to_float)
        self.assertAlmostEqual(float(cleaned_df.loc[2, "frac_med"]), 3.5)

    def test_all_missing_and_empty_dataframes_handled_cleanly(self) -> None:
        df_all_missing = pd.DataFrame(
            {
                "empty_num": [np.nan, np.nan],
                "empty_cat": ["null", ""],
                "ok": [1, 2],
            }
        )
        cleaned_df, report = dc.clean_data(
            df_all_missing,
            auto_parse_dates=False,
            remove_duplicates=False,
        )
        self.assertEqual(
            report.skipped_all_missing_columns,
            ("empty_num", "empty_cat"),
        )
        self.assertTrue(cleaned_df["empty_num"].isna().all())
        self.assertTrue(cleaned_df["empty_cat"].isna().all())

        empty_df = pd.DataFrame()
        cleaned_empty, empty_report = dc.clean_data(empty_df)
        self.assertTrue(cleaned_empty.empty)
        self.assertEqual(empty_report.initial_shape, (0, 0))
        self.assertEqual(empty_report.final_shape, (0, 0))

    def test_standardize_text_case_canonical_preserves_ids_and_acronyms(self) -> None:
        df = pd.DataFrame(
            {
                "Order_ID": ["ORD-1001", "ORD-1002", "ORD-1003", "ORD-1004"],
                "Category": ["electronics", "Electronics", "FURNITURE", "office supplies"],
                "Region": ["North", "north", "SOUTH", "West"],
                "Payment_Mode": ["UPI", "upi", "Card", "Cash"],
                "Customer_Name": ["  rohan sharma ", "PRIYA VERMA", "Neha Gupta", "Vikram Singh"],
                "tier": pd.Categorical(
                    ["low", "LOW", "High", "high"],
                    categories=["low", "LOW", "High", "high"],
                ),
            }
        )
        df_norm, _ = dc.normalize_placeholders(df)
        cleaned_df, changed = dc.standardize_text_case(df_norm, strategy="canonical")

        # ID column must stay untouched
        self.assertEqual(cleaned_df["Order_ID"].tolist(), ["ORD-1001", "ORD-1002", "ORD-1003", "ORD-1004"])
        self.assertNotIn("Order_ID", changed)

        self.assertEqual(
            cleaned_df["Category"].tolist(),
            ["Electronics", "Electronics", "Furniture", "Office Supplies"],
        )
        self.assertEqual(
            cleaned_df["Region"].tolist(),
            ["North", "North", "South", "West"],
        )
        self.assertEqual(
            cleaned_df["Payment_Mode"].tolist(),
            ["UPI", "UPI", "Card", "Cash"],
        )
        self.assertEqual(
            cleaned_df["Customer_Name"].tolist(),
            ["Rohan Sharma", "Priya Verma", "Neha Gupta", "Vikram Singh"],
        )
        self.assertTrue(isinstance(cleaned_df["tier"].dtype, pd.CategoricalDtype))
        self.assertEqual(list(cleaned_df["tier"].cat.categories), ["Low", "High"])

    def test_handle_missing_dates_strategies(self) -> None:
        df = pd.DataFrame(
            {
                "order_date": pd.to_datetime(["2026-01-05", None, "2026-01-09", "2026-01-05"]),
                "val": [1, 2, 3, 4],
            }
        )

        # Median normalizes date-only columns cleanly
        med_df, med_audit, _ = dc.handle_missing_dates(df, strategy="median")
        self.assertFalse(med_df["order_date"].isna().any())
        self.assertEqual(med_df.loc[1, "order_date"], pd.Timestamp("2026-01-05"))
        self.assertEqual(med_audit["order_date"].affected_count, 1)

        # Mode fills with most frequent timestamp
        mode_df, _, _ = dc.handle_missing_dates(df, strategy="mode")
        self.assertEqual(mode_df.loc[1, "order_date"], pd.Timestamp("2026-01-05"))

        # Drop removes NaT rows and resets index
        drop_df, drop_audit, _ = dc.handle_missing_dates(df, strategy="drop")
        self.assertEqual(len(drop_df), 3)
        self.assertEqual(drop_audit["order_date"].strategy, "drop")

        # ffill / bfill
        ff_df, _, _ = dc.handle_missing_dates(df, strategy="ffill")
        self.assertFalse(ff_df["order_date"].isna().any())

    def test_derive_missing_products_auto_and_guard(self) -> None:
        df_match = pd.DataFrame(
            {
                "Units_Sold": [2, 1, 3, 4],
                "Unit_Price": [15000, 18000, 8000, 500],
                "Revenue": [30000.0, np.nan, 24000.0, 2000.0],
            }
        )
        derived_df, audit = dc.derive_missing_products(df_match, auto_detect=True)
        self.assertEqual(audit["Revenue"].filled_count, 1)
        self.assertEqual(audit["Revenue"].formula, "Units_Sold * Unit_Price")
        self.assertAlmostEqual(float(derived_df.loc[1, "Revenue"]), 18000.0)

        # Guard: if existing totals don't match qty * price (e.g. tax/discounts applied), do not auto-derive
        df_mismatch = pd.DataFrame(
            {
                "Units_Sold": [2, 1, 3, 4],
                "Unit_Price": [100, 200, 300, 400],
                "Revenue": [250.0, np.nan, 999.0, 1800.0],
            }
        )
        untouched_df, no_audit = dc.derive_missing_products(df_mismatch, auto_detect=True)
        self.assertEqual(no_audit, {})
        self.assertTrue(pd.isna(untouched_df.loc[1, "Revenue"]))


class TestCleaningReportAndCLI(unittest.TestCase):
    def test_format_cleaning_report_includes_all_audit_sections(self) -> None:
        df = pd.DataFrame(
            {
                "id": [1, 1, 2, 3],
                "income": [50000.0, 50000.0, np.nan, 70000.0],
                "region": ["North", "North", "null", "South"],
                "joined": ["2026-01-01", "2026-01-01", "2026-02-01", "2026-03-01"],
                "all_na": [np.nan, np.nan, np.nan, np.nan],
            }
        )
        _, report = dc.clean_data(df, dataset_name="customers.csv")
        text = dc.format_cleaning_report(report)

        self.assertIn("DATA CLEANING AUDIT REPORT", text)
        self.assertIn("Dataset: customers.csv", text)
        self.assertIn("Exact duplicates dropped   : 1", text)
        self.assertIn("Placeholders normalized    : 1", text)
        self.assertIn("joined: 4 valid timestamps", text)
        self.assertIn("income: filled 1 missing with median 60000", text)
        self.assertIn("region: filled 1 missing with mode 'North'", text)
        self.assertIn("all_na: skipped (100% missing values)", text)

    def test_cli_main_saves_cleaned_csv_and_audit_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_csv = Path(tmpdir) / "raw.csv"
            out_csv = Path(tmpdir) / "out" / "cleaned.csv"
            out_report = Path(tmpdir) / "out" / "audit.txt"

            in_csv.write_text(
                "id,salary,dept,hired_at\n"
                "1,50000,Eng,2026-01-05\n"
                "1,50000,Eng,2026-01-05\n"
                "2,,null,2026-02-10\n"
                "3,70000,Eng,2026-03-15\n",
                encoding="utf-8",
            )

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                code = dc.main(
                    [
                        str(in_csv),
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

            cleaned_disk = pd.read_csv(out_csv)
            self.assertEqual(cleaned_disk.shape, (3, 4))
            self.assertFalse(cleaned_disk.isna().any().any())
            self.assertIn("Exact duplicates dropped   : 1", out_report.read_text(encoding="utf-8"))

    def test_cli_main_missing_file_returns_nonzero(self) -> None:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            code = dc.main(["does_not_exist_cleaner_test.csv"])

        self.assertEqual(code, 1)
        self.assertEqual(stdout_buf.getvalue(), "")
        self.assertIn("Dataset file not found", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
