import unittest

import pandas as pd

from scripts.eval_c3_dreams_channel_overlay import evaluate_pair


class EvalC3DreamsChannelOverlayTest(unittest.TestCase):
    def test_protects_leader_and_reports_new_coverage(self):
        base = {
            "rows": [
                {
                    "key": "Q1",
                    "metric_key": "TARGET",
                    "generated_top25": [
                        {"key": "LEADER", "smiles": "CC"},
                        {"key": "TARGET", "smiles": "CCC"},
                    ],
                }
            ]
        }
        channel = pd.DataFrame(
            {
                "molecule_id": ["Q1", "Q1"],
                "rank": [1, 2],
                "candidate_key": ["NEW", "LEADER"],
                "smiles": ["CO", "CC"],
                "rrf_score": [1.0, 0.5],
            }
        )

        result, per_query = evaluate_pair(
            base,
            channel,
            base_weight=0.5,
            rank_constant=2.0,
            preserve_top=1,
        )

        self.assertEqual(per_query.loc[0, "leader_after"], "LEADER")
        self.assertEqual(per_query.loc[0, "rank_before"], 2)
        self.assertGreaterEqual(per_query.loc[0, "n_after"], 2)
        self.assertEqual(result["lost_hits"], 0)

    def test_missing_channel_row_is_a_noop(self):
        base = {
            "rows": [
                {
                    "key": "Q1",
                    "metric_key": "TARGET",
                    "generated_top25": [
                        {"key": "TARGET", "smiles": "CC"},
                    ],
                }
            ]
        }
        channel = pd.DataFrame(
            columns=[
                "molecule_id",
                "rank",
                "candidate_key",
                "smiles",
                "rrf_score",
            ]
        )

        result, per_query = evaluate_pair(
            base,
            channel,
            base_weight=0.5,
            rank_constant=2.0,
            preserve_top=1,
        )

        self.assertEqual(per_query.loc[0, "rank_after"], 1)
        self.assertEqual(result["treatment"]["mrr"], 1.0)


if __name__ == "__main__":
    unittest.main()
