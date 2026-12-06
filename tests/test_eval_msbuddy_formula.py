import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.eval_msbuddy_formula import (
    infer_adduct_charge,
    load_query_records,
    summarize_annotations,
)


class MsbuddyFormulaEvaluationTest(unittest.TestCase):
    def test_infer_adduct_charge_handles_negative_and_singly_charged_adducts(self):
        self.assertEqual(infer_adduct_charge("[M+H]+"), 1)
        self.assertEqual(infer_adduct_charge("[M+CH3COO]-"), -1)
        self.assertEqual(infer_adduct_charge("[M+2Na]2+"), 2)

    def test_proxy_loader_uses_precursor_mz_and_ignores_neutral_mass(self):
        frame = pd.DataFrame(
            {
                "key14": ["KEY"],
                "formula": ["C6H6O"],
                "precursor_mz": [95.04914],
                "neutral_mass": [-999.0],
                "adduct": ["[M+H]+"],
                "ms2_mzs": [np.asarray([51.0, 77.0], dtype=np.float32)],
                "ms2_it": [np.asarray([10.0, 20.0], dtype=np.float64)],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proxy.parquet"
            frame.to_parquet(path, index=False)
            records = load_query_records(path, "proxy")

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["truth_formula"], "C6H6O")
        self.assertEqual(records[0]["charge"], 1)
        np.testing.assert_allclose(records[0]["mz"], [51.0, 77.0])

    def test_test_loader_uses_molecule_id_and_has_no_truth_formula(self):
        frame = pd.DataFrame(
            {
                "molecule_id": ["M1"],
                "precursor_mz": [95.04914],
                "adduct": ["[M+H]+"],
                "ms2_mzs": [np.asarray([51.0, 77.0], dtype=np.float64)],
                "ms2_normalized_intensities": [
                    np.asarray([10.0, 20.0], dtype=np.float64)
                ],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.parquet"
            frame.to_parquet(path, index=False)
            records = load_query_records(path, "test")

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["source_key"], "M1")
        self.assertIsNone(records[0]["truth_formula"])
        self.assertEqual(records[0]["charge"], 1)
        np.testing.assert_allclose(records[0]["mz"], [51.0, 77.0])
        np.testing.assert_allclose(records[0]["intensity"], [10.0, 20.0])

    def test_summary_counts_uncovered_formula_as_zero_credit(self):
        annotated = [
            {
                "query_id": "q0",
                "source_key": "A",
                "truth_formula": "C6H6O",
                "candidates": [
                    {"rank": 1, "formula": "C6H6"},
                    {"rank": 2, "formula": "C6H6O"},
                ],
            },
            {
                "query_id": "q1",
                "source_key": "B",
                "truth_formula": "C7H8O",
                "candidates": [{"rank": 1, "formula": "C6H6O"}],
            },
        ]

        summary, rows = summarize_annotations(annotated)

        self.assertEqual(summary["queries"], 2)
        self.assertEqual(summary["formula_coverage"], 0.5)
        self.assertEqual(summary["top1"], 0.0)
        self.assertEqual(summary["top5"], 0.5)
        self.assertEqual(summary["mrr@25"], 0.25)
        self.assertEqual(rows.loc[0, "truth_rank"], 2)
        self.assertTrue(pd.isna(rows.loc[1, "truth_rank"]))


if __name__ == "__main__":
    unittest.main()
