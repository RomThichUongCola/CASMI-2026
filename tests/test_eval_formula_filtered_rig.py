import unittest

import numpy as np
import pandas as pd

from scripts.eval_formula_filtered_rig import (
    paired_bootstrap,
    rank_rows,
    summarize,
)


class FormulaFilteredRigTest(unittest.TestCase):
    def test_rank_rows_filters_and_reorders_by_existing_rank(self):
        evidence = pd.DataFrame(
            {
                "molecule_id": ["c3p000"] * 3,
                "candidate_key": ["WRONG", "TARGET", "OTHER"],
                "final_rank": [1, 2, 3],
                "formula": ["C6H6", "C6H6O", "C7H8O"],
            }
        )
        query_meta = [
            (
                "TARGET",
                {
                    "truth_formula": "C6H6O",
                    "formula_candidates": ["C6H6", "C6H6O"],
                },
            )
        ]

        filtered = rank_rows(evidence, query_meta, top_k=2, mode="hard_filter")
        oracle = rank_rows(evidence, query_meta, top_k=None, oracle_formula=True)

        self.assertEqual(filtered.loc[0, "truth_rank"], 2)
        self.assertEqual(oracle.loc[0, "truth_rank"], 1)
        self.assertEqual(filtered.loc[0, "n_candidates_after"], 2)

    def test_stable_partition_keeps_candidate_when_truth_formula_is_missing(self):
        evidence = pd.DataFrame(
            {
                "molecule_id": ["c3p000"] * 3,
                "candidate_key": ["MATCH", "TARGET", "OTHER"],
                "final_rank": [1, 2, 3],
                "formula": ["C6H6", "C7H8O", "C8H10O"],
            }
        )
        query_meta = [
            (
                "TARGET",
                {
                    "truth_formula": "C7H8O",
                    "formula_candidates": ["C6H6"],
                },
            )
        ]

        partitioned = rank_rows(
            evidence,
            query_meta,
            top_k=1,
            mode="stable_partition",
        )

        self.assertEqual(partitioned.loc[0, "truth_rank"], 2)
        self.assertEqual(partitioned.loc[0, "n_candidates_after"], 3)

    def test_paired_bootstrap_reports_positive_delta(self):
        result = paired_bootstrap(
            np.asarray([0.0, 0.0, 0.5]),
            np.asarray([1.0, 0.0, 0.5]),
            n_boot=500,
        )

        self.assertAlmostEqual(result["delta"], 1.0 / 3.0)
        self.assertEqual(result["n_better"], 1)
        self.assertGreater(result["p_better"], 0.0)

    def test_summary_uses_recall_and_mrr_at_25(self):
        frame = pd.DataFrame(
            {
                "source_key": ["A", "B"],
                "recall25": [1, 0],
                "top1": [1, 0],
                "rr": [1.0, 0.0],
                "n_candidates_before": [25, 25],
                "n_candidates_after": [3, 4],
            }
        )

        summary = summarize(frame, frame, label="test", top_k=3)

        self.assertEqual(summary["recall25"], 0.5)
        self.assertEqual(summary["mrr@25"], 0.5)
        self.assertEqual(summary["paired_mrr_delta_vs_baseline"]["delta"], 0.0)


if __name__ == "__main__":
    unittest.main()
