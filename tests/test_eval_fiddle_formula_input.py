from __future__ import annotations

import unittest

from scripts.eval_fiddle_formula_input import (
    spectrum_is_encodable,
    summarize_formula_results,
)


class EncodableSpectrumTests(unittest.TestCase):
    def test_accepts_supported_adduct_with_five_valid_peaks(self) -> None:
        record = {
            "adduct": "[M+H]+",
            "mz_array": [50, 60, 70, 80, 90],
            "intensity_array": [1, 1, 1, 1, 1],
        }
        self.assertTrue(spectrum_is_encodable(record))

    def test_rejects_unsupported_adduct(self) -> None:
        record = {
            "adduct": "[M]+",
            "mz_array": [50, 60, 70, 80, 90],
            "intensity_array": [1, 1, 1, 1, 1],
        }
        self.assertFalse(spectrum_is_encodable(record))


class FormulaSummaryTests(unittest.TestCase):
    def test_scores_truth_formula_rank(self) -> None:
        records = [
            {"id": "a", "truth_formula": "C2H6"},
            {"id": "b", "truth_formula": "C3H8"},
        ]
        predictions = [
            {
                "id": "a",
                "candidates": [
                    {"formula": "CH4"},
                    {"formula": "C2 H6"},
                ],
            },
            {
                "id": "b",
                "candidates": [{"formula": "C3H8"}],
            },
        ]
        summary = summarize_formula_results(
            records=records,
            predictions=predictions,
        )
        self.assertEqual(summary["queries"], 2)
        self.assertEqual(summary["truth_formula_found"], 2)
        self.assertEqual(summary["top1"], 0.5)
        self.assertEqual(summary["mrr@25"], 0.75)


if __name__ == "__main__":
    unittest.main()
