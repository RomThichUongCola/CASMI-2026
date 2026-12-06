import unittest

from scripts.eval_c3_external_fragment_stress import (
    load_candidate_report_rows,
    summarize_paired_ranks,
)


class ExternalFragmentStressTest(unittest.TestCase):
    def test_candidate_report_rows_preserve_target_and_baseline(self):
        report = {
            "rows": [
                {
                    "key": "query-key",
                    "metric_key": "target-key",
                    "generated_top25": [
                        {
                            "key": "candidate-key",
                            "smiles": "CCO",
                            "score": 0.5,
                        }
                    ],
                }
            ]
        }

        rows = load_candidate_report_rows(
            report,
            candidate_field="generated_top25",
        )

        self.assertEqual(rows[0]["molecule_id"], "query-key")
        self.assertEqual(rows[0]["target"], "target-key")
        self.assertEqual(rows[0]["candidates"][0]["candidate_key"], "candidate-key")

    def test_paired_rank_summary_uses_reciprocal_rank(self):
        summary = summarize_paired_ranks(
            baseline_ranks=[None, 2, 4],
            variant_ranks=[None, 1, 2],
            n_boot=200,
            seed=2026,
        )

        self.assertAlmostEqual(summary["baseline_mrr"], 0.25)
        self.assertAlmostEqual(summary["variant_mrr"], 0.5)
        self.assertAlmostEqual(summary["delta"], 0.25)
        self.assertEqual(summary["better"], 2)
        self.assertEqual(summary["worse"], 0)


if __name__ == "__main__":
    unittest.main()
