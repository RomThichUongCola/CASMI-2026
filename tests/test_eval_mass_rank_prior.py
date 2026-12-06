import unittest

import pandas as pd

from scripts.eval_mass_rank_prior import (
    evaluate_table,
    source_counts_from_columns,
)
from src.casmi.mass_prior import MassPriorConfig


class EvalMassRankPriorTest(unittest.TestCase):
    def test_source_counts_use_only_requested_membership_columns(self):
        frame = pd.DataFrame(
            [
                {
                    "rank_base": 1.0,
                    "rank_eng": None,
                    "rank_pref": 1.0,
                    "n_sources": 6.0,
                },
                {
                    "rank_base": 2.0,
                    "rank_eng": 2.0,
                    "rank_pref": 2.0,
                    "n_sources": 6.0,
                },
            ]
        )

        counts = source_counts_from_columns(
            frame,
            ("rank_base", "rank_eng"),
        )

        self.assertEqual(counts.tolist(), [1, 2])

    def test_base_plus_engine2_support_moves_truth_to_rank_one(self):
        frame = pd.DataFrame(
            [
                {
                    "query": "q1",
                    "identity": "leader",
                    "rank_base": 1.0,
                    "rank_eng": 1.0,
                    "rank_pref": 1.0,
                    "mass_ppm": 12.0,
                    "label": 0,
                    "library_max": 0.2,
                    "n_sources": 6.0,
                },
                {
                    "query": "q1",
                    "identity": "truth",
                    "rank_base": 2.0,
                    "rank_eng": 2.0,
                    "rank_pref": None,
                    "mass_ppm": -1.5,
                    "label": 1,
                    "library_max": 0.2,
                    "n_sources": 1.0,
                },
            ]
        )
        config = MassPriorConfig(
            center_ppm=-1.5,
            free_ppm=3.0,
            leader_off_ppm=5.0,
            library_tau=0.9,
            search_ranks=3,
            min_sources=2,
        )

        report, per_query = evaluate_table(
            frame,
            config=config,
            source_columns=("rank_base", "rank_eng"),
        )

        self.assertEqual(per_query.loc[0, "status"], "moved")
        self.assertEqual(per_query.loc[0, "truth_rank_after"], 1)
        self.assertEqual(report["paired"]["delta"], 0.5)
        self.assertTrue(report["candidate_arrays_unchanged"])
        self.assertEqual(report["truth_rank_losses"], 0)

    def test_eval_ignores_leaky_columns_and_precomputed_n_sources(self):
        frame = pd.DataFrame(
            [
                {
                    "query": "q1",
                    "identity": "leader",
                    "rank_base": 1.0,
                    "rank_eng": 1.0,
                    "rank_pref": 1.0,
                    "rank_tail": 1.0,
                    "rank_overflow": 1.0,
                    "mass_ppm": 12.0,
                    "label": 0,
                    "library_max": 0.2,
                    "n_sources": 6.0,
                },
                {
                    "query": "q1",
                    "identity": "truth",
                    "rank_base": 2.0,
                    "rank_eng": None,
                    "rank_pref": 2.0,
                    "rank_tail": 2.0,
                    "rank_overflow": 2.0,
                    "mass_ppm": -1.5,
                    "label": 1,
                    "library_max": 0.2,
                    "n_sources": 6.0,
                },
            ]
        )
        config = MassPriorConfig(
            center_ppm=-1.5,
            free_ppm=3.0,
            leader_off_ppm=5.0,
            library_tau=0.9,
            search_ranks=3,
            min_sources=2,
        )

        report, per_query = evaluate_table(
            frame,
            config=config,
            source_columns=("rank_base", "rank_eng"),
        )

        self.assertEqual(
            per_query.loc[0, "status"],
            "no_close_tail_candidate",
        )
        self.assertEqual(per_query.loc[0, "truth_rank_after"], 2)
        self.assertEqual(report["paired"]["delta"], 0.0)
        self.assertTrue(report["candidate_arrays_unchanged"])
        self.assertEqual(report["truth_rank_losses"], 0)


if __name__ == "__main__":
    unittest.main()
