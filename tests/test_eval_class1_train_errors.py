import unittest

import numpy as np

from scripts.eval_class1_train_errors import (
    aggregate_query_bests,
    rerank_same_formula_slots,
    spectra_compatible,
    top_candidate_keys,
)


class TestSameFormulaRerank(unittest.TestCase):
    def setUp(self):
        self.order = np.array([0, 1, 2, 3], dtype=np.int64)
        self.candidates = np.array(["A", "B", "C", "D"], dtype=object)
        self.formulas = {"A": "C10", "B": "C10", "C": "C10", "D": "C11"}

    def test_fragment_evidence_can_swap_same_formula_top1(self):
        fragment = {"A": 0.2, "B": 0.9, "C": 0.1}

        result = rerank_same_formula_slots(
            self.order,
            self.candidates,
            self.formulas,
            fragment,
            weight=1.0,
            top_k=3,
        )

        self.assertEqual(result.tolist(), [1, 0, 2, 3])

    def test_zero_weight_is_noop(self):
        fragment = {"A": 0.2, "B": 0.9, "C": 0.1}

        result = rerank_same_formula_slots(
            self.order,
            self.candidates,
            self.formulas,
            fragment,
            weight=0.0,
            top_k=3,
        )

        self.assertEqual(result.tolist(), self.order.tolist())

    def test_missing_fragment_scores_are_noop(self):
        result = rerank_same_formula_slots(
            self.order,
            self.candidates,
            self.formulas,
            {"A": None, "B": None, "C": None},
            weight=1.0,
            top_k=3,
        )

        self.assertEqual(result.tolist(), self.order.tolist())

    def test_freeze_top1_leaves_leader_and_reranks_remaining_slots(self):
        fragment = {"A": 0.9, "B": 0.1, "C": 0.8}

        result = rerank_same_formula_slots(
            self.order,
            self.candidates,
            self.formulas,
            fragment,
            weight=1.0,
            top_k=4,
            freeze_top1=True,
        )

        self.assertEqual(result.tolist(), [0, 2, 1, 3])


class TestTopCandidateKeys(unittest.TestCase):
    def test_returns_only_ranked_keys_without_unsupported_tail(self):
        candidates = np.array(["A", "B", "C", "D"], dtype=object)
        order = np.array([2, 0], dtype=np.int64)

        result = top_candidate_keys(candidates, order, limit=25)

        self.assertEqual(result, ["C", "A"])

    def test_limit_applies_to_ranked_order(self):
        candidates = np.array(["A", "B", "C"], dtype=object)
        order = np.array([1, 2, 0], dtype=np.int64)

        result = top_candidate_keys(candidates, order, limit=2)

        self.assertEqual(result, ["B", "C"])


class TestAggregateQueryBests(unittest.TestCase):
    def test_max_uses_best_single_query_match(self):
        result = aggregate_query_bests([0.2, 0.9, 0.4], mode="max")

        self.assertEqual(result, 0.9)

    def test_mean_penalises_one_spurious_query_match(self):
        result = aggregate_query_bests([0.2, 0.9, 0.4], mode="mean")

        self.assertAlmostEqual(result, 0.5)

    def test_top2_mean_uses_two_best_queries(self):
        result = aggregate_query_bests([0.2, 0.9, 0.4], mode="top2_mean")

        self.assertAlmostEqual(result, 0.65)

    def test_all_missing_scores_stay_unsupported(self):
        result = aggregate_query_bests([float("-inf"), float("nan")], mode="mean")

        self.assertEqual(result, float("-inf"))


class TestSpectraCompatible(unittest.TestCase):
    def test_same_adduct_requires_exact_adduct_match(self):
        self.assertTrue(spectra_compatible(
            "[M+H]+", "timsTOF", "[M+H]+", "Orbitrap", mode="same_adduct",
        ))
        self.assertFalse(spectra_compatible(
            "[M+H]+", "timsTOF", "[M+Na]+", "timsTOF", mode="same_adduct",
        ))

    def test_same_instrument_requires_exact_instrument_match(self):
        self.assertFalse(spectra_compatible(
            "[M+H]+", "timsTOF", "[M+Na]+", "Orbitrap", mode="same_instrument",
        ))

    def test_all_mode_matches_every_pair(self):
        self.assertTrue(spectra_compatible(
            "[M+H]+", "timsTOF", "[M+Na]+", "Orbitrap", mode="all",
        ))


if __name__ == "__main__":
    unittest.main()
