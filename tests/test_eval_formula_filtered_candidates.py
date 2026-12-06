import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.eval_formula_filtered_candidates import (
    filter_by_formulas,
    load_formula_sets,
    partition_by_formulas,
    score_candidate_rows,
)


class FormulaFilteredCandidatesTest(unittest.TestCase):
    def test_filter_preserves_order_and_removes_other_formulas(self):
        candidates = [
            {"key": "A", "smiles": "c1ccccc1"},
            {"key": "B", "smiles": "Oc1ccccc1"},
            {"key": "C", "smiles": "CC"},
        ]

        filtered = filter_by_formulas(candidates, {"C6H6O"})

        self.assertEqual([candidate["key"] for candidate in filtered], ["B"])

    def test_partition_keeps_mismatched_candidates_after_matches(self):
        candidates = [
            {"key": "A", "smiles": "c1ccccc1"},
            {"key": "B", "smiles": "Oc1ccccc1"},
            {"key": "C", "smiles": "CC"},
        ]

        ordered = partition_by_formulas(candidates, {"C6H6O"})

        self.assertEqual([candidate["key"] for candidate in ordered], ["B", "A", "C"])

    def test_score_reports_mrr_after_formula_filter(self):
        rows = [
            {
                "key": "TARGET",
                "metric_key": "TARGET",
                "truth_formula": "C6H6O",
                "generated_top25": [
                    {"key": "FIRST", "smiles": "c1ccccc1"},
                    {"key": "TARGET", "smiles": "Oc1ccccc1"},
                ],
            }
        ]

        summary, per_query = score_candidate_rows(
            rows,
            candidate_field="generated_top25",
            formula_by_key={"TARGET": {"C6H6O"}},
        )

        self.assertEqual(summary["recall25"], 1.0)
        self.assertEqual(summary["mrr@25"], 1.0)
        self.assertEqual(per_query.loc[0, "truth_rank"], 1)

    def test_load_formula_sets_limits_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "per_query.csv"
            pd.DataFrame(
                {
                    "source_key": ["A"],
                    "truth_formula": ["C6H6O"],
                    "formula_candidates": ["C6H6;C6H6O"],
                }
            ).to_csv(path, index=False)

            formulas, truth = load_formula_sets(path, top_k=1)

        self.assertEqual(formulas["A"], {"C6H6"})
        self.assertEqual(truth["A"], "C6H6O")


if __name__ == "__main__":
    unittest.main()
