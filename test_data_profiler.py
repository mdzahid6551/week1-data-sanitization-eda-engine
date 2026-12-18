"""Unit tests for data_profiler.py."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import data_profiler as dp


class TestLoadDataset(unittest.TestCase):
    def test_load_valid_csv_and_custom_delimiter(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample.csv"
            csv_path.write_text("id,name,score\n1,Alice,95.5\n2,Bob,88.0\n", encoding="utf-8")

            df = dp.load_dataset(csv_path)
            self.assertEqual(df.shape, (2, 3))
            self.assertEqual(list(df.columns), ["id", "name", "score"])

            tsv_path = Path(tmpdir) / "sample.tsv"
            tsv_path.write_text("id\tname\n1\tAlice\n", encoding="utf-8")
            df_tsv = dp.load_dataset(tsv_path, sep="\t")
            self.assertEqual(df_tsv.shape, (1, 2))

    def test_load_missing_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            dp.load_dataset("definitely_does_not_exist_12345.csv")

    def test_load_directory_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                dp.load_dataset(tmpdir)

    def test_load_empty_csv_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_path = Path(tmpdir) / "empty.csv"
            empty_path.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                dp.load_dataset(empty_path)


class TestProfilingMetrics(unittest.TestCase):
    def test_missing_values_counts_percentages_and_sorting(self) -> None:
        df = pd.DataFrame(
            {
                "complete_col": [1, 2, 3, 4],
                "half_missing": [10.0, np.nan, 30.0, np.nan],
                "mostly_missing": [None, None, None, "ok"],
                "also_complete": ["a", "b", "c", "d"],
            }
        )

        sorted_summary = dp.summarize_missing_values(df, sort_descending=True)
        self.assertEqual(
            list(sorted_summary.index),
            ["mostly_missing", "half_missing", "complete_col", "also_complete"],
        )
        self.assertEqual(int(sorted_summary.loc["mostly_missing", "missing_count"]), 3)
        self.assertAlmostEqual(float(sorted_summary.loc["mostly_missing", "missing_pct"]), 75.0)
        self.assertEqual(int(sorted_summary.loc["mostly_missing", "non_null_count"]), 1)
        self.assertEqual(int(sorted_summary.loc["half_missing", "missing_count"]), 2)
        self.assertAlmostEqual(float(sorted_summary.loc["half_missing", "missing_pct"]), 50.0)
        self.assertEqual(int(sorted_summary.loc["complete_col", "missing_count"]), 0)
        self.assertAlmostEqual(float(sorted_summary.loc["complete_col", "missing_pct"]), 0.0)

        unsorted_summary = dp.summarize_missing_values(df, sort_descending=False)
        self.assertEqual(list(unsorted_summary.index), list(df.columns))
        self.assertIsNone(df.columns.name)

    def test_missing_values_zero_row_and_zero_col_dataframes(self) -> None:
        df_zero_rows = pd.DataFrame(
            {
                "num": pd.Series(dtype="float64"),
                "txt": pd.Series(dtype="str"),
            }
        )
        summary = dp.summarize_missing_values(df_zero_rows)
        self.assertEqual(len(summary), 2)
        self.assertTrue((summary["missing_count"] == 0).all())
        self.assertTrue((summary["missing_pct"] == 0.0).all())

        df_empty = pd.DataFrame()
        empty_summary = dp.summarize_missing_values(df_empty)
        self.assertTrue(empty_summary.empty)

    def test_count_exact_duplicates(self) -> None:
        df = pd.DataFrame(
            {
                "a": [1, 2, 1, 1, 3],
                "b": ["x", "y", "x", "x", "z"],
            }
        )
        self.assertEqual(dp.count_exact_duplicates(df), 2)
        self.assertEqual(dp.count_exact_duplicates(df.drop_duplicates()), 0)
        self.assertEqual(dp.count_exact_duplicates(pd.DataFrame()), 0)

    def test_numeric_categorical_and_datetime_summaries(self) -> None:
        df = pd.DataFrame(
            {
                "age": [20, 30, 40, 20],
                "nullable_score": pd.Series([10, 20, pd.NA, 10], dtype="Int64"),
                "city": ["NY", "SF", "NY", None],
                "tier": pd.Categorical(["gold", "silver", "gold", "gold"]),
                "active": [True, False, True, True],
                "created_at": pd.to_datetime(
                    ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-01"]
                ),
            }
        )

        num_summary = dp.summarize_numeric_columns(df)
        self.assertIsNotNone(num_summary)
        self.assertEqual(list(num_summary.columns), ["age", "nullable_score"])
        self.assertAlmostEqual(float(num_summary.loc["mean", "age"]), 27.5)

        cat_summary = dp.summarize_categorical_columns(df)
        self.assertIsNotNone(cat_summary)
        self.assertEqual(list(cat_summary.columns), ["city", "tier", "active"])
        self.assertEqual(cat_summary.loc["top", "city"], "NY")
        self.assertEqual(int(cat_summary.loc["freq", "city"]), 2)

        dt_summary = dp.summarize_datetime_columns(df)
        self.assertIsNotNone(dt_summary)
        self.assertEqual(list(dt_summary.columns), ["created_at"])

    def test_absent_numeric_or_categorical_columns_handled_cleanly(self) -> None:
        df_num_only = pd.DataFrame({"x": [1, 2, 3]})
        profile_num = dp.profile_dataframe(df_num_only, dataset_name="num_only.csv")
        self.assertIsNotNone(profile_num.numeric_summary)
        self.assertIsNone(profile_num.categorical_summary)
        report_num = dp.format_profile_report(profile_num)
        self.assertIn("No categorical columns found in the dataset.", report_num)

        df_cat_only = pd.DataFrame({"s": ["a", "b", "a"]})
        profile_cat = dp.profile_dataframe(df_cat_only, dataset_name="cat_only.csv")
        self.assertIsNone(profile_cat.numeric_summary)
        self.assertIsNotNone(profile_cat.categorical_summary)
        report_cat = dp.format_profile_report(profile_cat)
        self.assertIn("No numeric columns found in the dataset.", report_cat)

    def test_capture_dataframe_info_wide_dataframe(self) -> None:
        df_wide = pd.DataFrame({f"col_{i}": [i, i + 1] for i in range(110)})
        info_str = dp.capture_dataframe_info(df_wide)
        self.assertIn("Data columns (total 110 columns):", info_str)
        self.assertIn("col_109", info_str)


class TestEndToEndAndCLI(unittest.TestCase):
    def test_report_contains_all_required_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "employees.csv"
            csv_path.write_text(
                "emp_id,department,salary,active\n"
                "1,Engineering,100000,True\n"
                "2,Sales,80000,True\n"
                "1,Engineering,100000,True\n"
                "3,,90000,False\n"
                "4,Engineering,,True\n",
                encoding="utf-8",
            )

            profile = dp.profile_csv(csv_path)
            report = dp.format_profile_report(profile)

            self.assertEqual(profile.shape, (5, 4))
            self.assertEqual(profile.duplicate_rows, 1)
            self.assertEqual(profile.total_missing_cells, 2)

            self.assertIn("1. Dataset Shape", report)
            self.assertIn("Shape               : (5, 4)", report)
            self.assertIn("2. Dataset Info (df.info())", report)
            self.assertIn("Data columns (total 4 columns):", report)
            self.assertIn("3. Missing Values per Column", report)
            self.assertIn("20.00%", report)
            self.assertIn("4. Exact Duplicate Rows", report)
            self.assertIn("Total exact duplicate rows : 1 (20.00% of 5 rows)", report)
            self.assertIn("5. Numeric Columns Summary (df.describe())", report)
            self.assertIn("salary", report)
            self.assertIn("6. Categorical Columns Summary (df.describe())", report)
            self.assertIn("department", report)
            self.assertNotIn("7. Datetime Columns Summary", report)

    def test_cli_main_success_and_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "input.csv"
            out_path = Path(tmpdir) / "nested" / "report.txt"
            csv_path.write_text("a,b\n1,x\n2,y\n1,x\n", encoding="utf-8")

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                exit_code = dp.main([str(csv_path), "--output", str(out_path)])

            self.assertEqual(exit_code, 0)
            self.assertEqual(stderr_buf.getvalue(), "")
            self.assertTrue(out_path.exists())
            saved_text = out_path.read_text(encoding="utf-8")
            self.assertIn("INITIAL DATA PROFILING REPORT", stdout_buf.getvalue())
            self.assertIn("Total exact duplicate rows : 1", saved_text)

    def test_cli_main_missing_file_returns_nonzero(self) -> None:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exit_code = dp.main(["missing_dataset_999.csv"])

        self.assertEqual(exit_code, 1)
        self.assertEqual(stdout_buf.getvalue(), "")
        self.assertIn("Dataset file not found", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
