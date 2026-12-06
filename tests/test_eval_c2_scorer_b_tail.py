import unittest

import numpy as np
import pandas as pd

from scripts.eval_c2_scorer_b_tail import (
    _base_order,
    _metrics,
    _tail_order,
    _zscore,
)


class EvalC2ScorerBTailTest(unittest.TestCase):
    def test_zscore_is_per_query_and_marks_nonfinite(self):
        values = _zscore(np.asarray([1.0, 2.0, np.nan, 3.0]))

        self.assertAlmostEqual(float(values[[0, 1, 3]].mean()), 0.0, places=7)
        self.assertEqual(values[2], -8.0)
        self.assertGreater(values[3], values[1])

    def test_tail_order_keeps_leader_and_ranks_scores(self):
        order = _tail_order(
            ["LEADER", "A", "B", "C"],
            {"LEADER": 100.0, "A": 0.2, "B": 0.8, "C": 0.1},
        )

        self.assertEqual(order, ["LEADER", "B", "A", "C"])

    def test_base_order_uses_only_ranked_base_candidates(self):
        frame = pd.DataFrame(
            {
                "query": ["q"] * 4,
                "identity": ["L", "A", "OUT", "B"],
                "smiles": ["C"] * 4,
                "rank_base": [1, 2, np.nan, 3],
            }
        )

        self.assertEqual(_base_order(frame), ["L", "A", "B"])

    def test_metrics_report_candidate_rank(self):
        result = _metrics(
            {"q1": ["A", "B"], "q2": ["A"]},
            {"q1": "B", "q2": "Z"},
        )

        self.assertEqual(result["covered"], 1)
        self.assertAlmostEqual(result["mrr"], 0.25)


if __name__ == "__main__":
    unittest.main()
