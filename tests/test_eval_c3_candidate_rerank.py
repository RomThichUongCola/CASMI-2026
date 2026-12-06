import unittest

from scripts.eval_c3_candidate_rerank import rerank_report, summarize


class CandidateRerankTest(unittest.TestCase):
    def test_support_can_promote_a_fragment_candidate(self):
        payload = {
            "rows": [
                {
                    "key": "q1",
                    "metric_key": "truth",
                    "generated_top25": [
                        {
                            "key": "leader",
                            "score": 0.80,
                            "method": "manual",
                            "support": 0,
                        },
                        {
                            "key": "truth",
                            "score": 0.79,
                            "method": "fragment",
                            "support": 100,
                        },
                    ],
                }
            ]
        }

        _before, after = rerank_report(payload, support_boost=0.05)

        self.assertEqual(after[0]["rank_before"], 2)
        self.assertEqual(after[0]["rank_after"], 1)
        self.assertTrue(after[0]["top1_after"])
        self.assertAlmostEqual(after[0]["rr_after"], 1.0)

    def test_missing_truth_gets_zero_rr(self):
        payload = {
            "rows": [
                {
                    "key": "q1",
                    "metric_key": "absent",
                    "generated_top25": [
                        {
                            "key": "leader",
                            "score": 0.8,
                            "method": "fragment",
                            "support": 1,
                        }
                    ],
                }
            ]
        }

        _before, after = rerank_report(payload, support_boost=0.05)
        result = summarize(after, n_boot=100, seed=0)

        self.assertEqual(result["coverage_after"], 0.0)
        self.assertEqual(result["mrr_after"], 0.0)


if __name__ == "__main__":
    unittest.main()
