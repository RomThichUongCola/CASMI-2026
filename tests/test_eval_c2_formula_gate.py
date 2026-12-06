import unittest

import pandas as pd

from scripts.eval_c2_formula_gate import formula_sets, order_policy


class OrderPolicyGateTest(unittest.TestCase):
    def _frame(self):
        return pd.DataFrame(
            {
                "candidate_key": ["truth", "near", "far"],
                "abs_ppm": [2.0, 0.1, 5.0],
                "fp_tanimoto": [0.9, 0.1, 0.2],
                "formula_match": [True, False, False],
                "formula_top1": [False, False, False],
                "formula_top5": [True, False, False],
            }
        )

    def test_top5_gate_promotes_formula_match(self):
        ordered = order_policy(self._frame(), "top5.ppm")
        self.assertEqual(ordered[0], "truth")

    def test_empty_gate_falls_back_to_mass_order(self):
        # top1 gate matches nothing -> the policy must behave like none.ppm
        ordered = order_policy(self._frame(), "top1.ppm")
        self.assertEqual(ordered, ["near", "truth", "far"])

    def test_blend_scorer_uses_fingerprint(self):
        ordered = order_policy(self._frame(), "top5.fp")
        self.assertEqual(ordered[0], "truth")


class FormulaSetsTest(unittest.TestCase):
    def test_formula_sets_respect_top_k(self):
        per_query = pd.DataFrame(
            {
                "source_key": ["A"],
                "formula_candidates": ["C1;C2;C3"],
            }
        )
        self.assertEqual(formula_sets(per_query, 1), {"A": {"C1"}})
        self.assertEqual(formula_sets(per_query, 2), {"A": {"C1", "C2"}})

    def test_missing_formula_column_is_empty_set(self):
        per_query = pd.DataFrame({"source_key": ["A"], "formula_candidates": [None]})
        self.assertEqual(formula_sets(per_query, 5), {"A": set()})


if __name__ == "__main__":
    unittest.main()
