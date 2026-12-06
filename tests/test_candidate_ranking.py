import unittest

from src.casmi.candidate_ranking import (
    blend_score_maps,
    protect_prefix,
    rank_metrics,
    reciprocal_rank_scores,
    zscore,
)


class CandidateRankingTest(unittest.TestCase):
    def test_reciprocal_rank_scores_deduplicate_by_identity(self):
        sources = {
            "primary": [("A", "first-a"), ("B", "first-b")],
            "secondary": [("B", "duplicate-b"), ("C", "only-c"), ("A", "dup-a")],
        }

        scores = reciprocal_rank_scores(
            sources,
            weights={"primary": 2.0, "secondary": 1.0},
            rank_constant=0.0,
        )

        self.assertAlmostEqual(scores["A"], 2.0 + 1.0 / 3.0)
        self.assertEqual(scores["B"], 1.0 + 1.0)
        self.assertEqual(scores["C"], 1.0 / 2.0)

    def test_zscore_assigns_missing_values_the_query_mean(self):
        values = {"A": 1.0, "B": 2.0, "C": None, "D": 3.0}

        result = zscore(values)

        self.assertAlmostEqual(result["A"], -1.0)
        self.assertAlmostEqual(result["B"], 0.0)
        self.assertEqual(result["C"], 0.0)
        self.assertAlmostEqual(result["D"], 1.0)

    def test_blend_uses_neutral_zscore_for_unscored_candidate(self):
        base = {"A": 3.0, "B": 2.0, "C": 1.0}
        glacier = {"A": -2.0, "B": 2.0}

        result = blend_score_maps(base, glacier, secondary_weight=0.5)

        self.assertGreater(result["B"], result["C"])
        self.assertGreater(result["A"], result["C"])
        self.assertAlmostEqual(result["A"], 1.0 - 0.5 / (2.0**0.5))

    def test_rank_metrics_treat_missing_and_beyond_cutoff_as_zero(self):
        result = rank_metrics(
            {
                "hit1": ["A", "B"],
                "hit2": ["B", "A"],
                "miss": ["B", "C"],
                "over25": ["A"] + [f"X{index}" for index in range(25)] + ["B"],
            },
            {
                "hit1": "A",
                "hit2": "A",
                "miss": "A",
                "over25": "B",
            },
        )

        self.assertEqual(result["molecules"], 4)
        self.assertEqual(result["covered"], 2)
        self.assertAlmostEqual(result["mrr"], (1.0 + 0.5) / 4.0)
        self.assertAlmostEqual(result["top1"], 1.0 / 4.0)

    def test_protect_prefix_keeps_original_top1_without_duplicate(self):
        result = protect_prefix(
            original=["A", "B", "C"],
            reranked=["C", "B", "A", "D"],
            prefix=1,
            limit=4,
        )

        self.assertEqual(result, ["A", "C", "B", "D"])


if __name__ == "__main__":
    unittest.main()
