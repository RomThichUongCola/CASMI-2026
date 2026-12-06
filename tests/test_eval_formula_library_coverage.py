import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.eval_formula_library_coverage import (
    evaluate_library,
    formula_exact_mass,
    load_formula_queries,
)


class FormulaLibraryCoverageTest(unittest.TestCase):
    def test_formula_exact_mass_matches_benzene(self):
        self.assertAlmostEqual(formula_exact_mass("C6H6"), 78.046950, places=5)

    def test_library_filter_keeps_requested_formulas_and_truth_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            per_query_path = root / "per_query.csv"
            pd.DataFrame(
                {
                    "query_id": ["q0", "q1"],
                    "source_key": ["KEY0", "KEY1"],
                    "truth_formula": ["C6H6O", "C7H8O"],
                    "truth_rank": [2, None],
                    "formula_candidates": ["C6H6;C6H6O", "C6H6O"],
                }
            ).to_csv(per_query_path, index=False)
            library_path = root / "library.parquet"
            pd.DataFrame(
                {
                    "smiles": ["c1ccccc1", "Oc1ccccc1", "Cc1ccccc1O"],
                    "inchikey14": ["KEYBENZENE", "KEY0", "KEYOTHER"],
                    "exact_mass": [78.04695, 94.041865, 108.057515],
                }
            ).to_parquet(library_path, index=False)

            queries = load_formula_queries(per_query_path, top_k=2)
            summary, rows = evaluate_library(
                queries,
                [library_path],
                top_k=2,
                ppm=10,
            )

        self.assertEqual(summary["queries"], 2)
        self.assertEqual(summary["truth_formula_coverage"], 0.5)
        self.assertEqual(summary["truth_structure_coverage"], 0.5)
        self.assertEqual(rows.loc[0, "truth_structure_found"], 1)
        self.assertEqual(rows.loc[1, "truth_structure_found"], 0)


if __name__ == "__main__":
    unittest.main()
