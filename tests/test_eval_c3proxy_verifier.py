import unittest

import numpy as np
import pandas as pd

from scripts.eval_c3proxy_verifier import (
    apply_rank_mode,
    prepare_features,
    rank_metrics,
    rerank_tail,
)


class C3ProxyVerifierTest(unittest.TestCase):
    def test_rerank_tail_freezes_leader_and_can_promote_truth_to_rank_two(self):
        frame = pd.DataFrame(
            [
                {
                    "molecule_id": "m1",
                    "candidate_key": "A",
                    "baseline_rank": 1,
                    "verifier_score": 0.1,
                },
                {
                    "molecule_id": "m1",
                    "candidate_key": "B",
                    "baseline_rank": 2,
                    "verifier_score": 0.2,
                },
                {
                    "molecule_id": "m1",
                    "candidate_key": "C",
                    "baseline_rank": 3,
                    "verifier_score": 0.9,
                },
            ]
        )

        result = rerank_tail(frame, slots=2)
        self.assertEqual(
            result.sort_values("rerank_rank")["candidate_key"].tolist(),
            ["A", "C", "B"],
        )
        self.assertEqual(rank_metrics(result, {"m1": "C"}, "rerank_rank")["mrr"], 0.5)
        self.assertEqual(rank_metrics(result, {"m1": "C"}, "baseline_rank")["mrr"], 1 / 3)

    def test_rerank_tail_keeps_all_candidates_and_coverage(self):
        frame = pd.DataFrame(
            [
                {
                    "molecule_id": "m1",
                    "candidate_key": "A",
                    "baseline_rank": 1,
                    "verifier_score": 0.1,
                },
                {
                    "molecule_id": "m1",
                    "candidate_key": "B",
                    "baseline_rank": 2,
                    "verifier_score": 0.2,
                },
                {
                    "molecule_id": "m1",
                    "candidate_key": "C",
                    "baseline_rank": 3,
                    "verifier_score": 0.3,
                },
            ]
        )
        result = rerank_tail(frame, slots=2)
        self.assertEqual(len(result), len(frame))
        self.assertEqual(set(result.candidate_key), set(frame.candidate_key))
        self.assertTrue(np.isfinite(result.rerank_rank).all())
        self.assertEqual(
            rank_metrics(result, {"m1": "C"}, "rerank_rank")["coverage"],
            rank_metrics(result, {"m1": "C"}, "baseline_rank")["coverage"],
        )

    def test_prepare_features_fills_the_panel_contract(self):
        frame = pd.DataFrame(
            [
                {
                    "molecule_id": "m1",
                    "candidate_key": "A",
                    "baseline_rank": 1,
                    "lib_max": 0.95,
                }
            ]
        )
        matrix = prepare_features(
            frame,
            [
                "rank",
                "ranker_score",
                "log_popularity",
                "lib_high",
                "log_substances",
                "np_flags",
            ],
        )
        self.assertEqual(matrix.shape, (1, 6))
        self.assertTrue(matrix.notna().all().all())
        self.assertAlmostEqual(matrix.loc[0, "lib_high"], 1.0)
        missing = prepare_features(
            pd.DataFrame([{"molecule_id": "m1", "candidate_key": "A"}]),
            ["lib_high", "lib_max"],
        )
        self.assertEqual(float(missing.loc[0, "lib_high"]), 0.0)
        self.assertEqual(float(missing.loc[0, "lib_max"]), 0.0)

    def test_prefusion_rank_mode_recomputes_ranker_features(self):
        frame = pd.DataFrame(
            [
                {
                    "molecule_id": "m1",
                    "candidate_key": "A",
                    "baseline_rank": 1,
                    "prefusion_rank": 0,
                },
                {
                    "molecule_id": "m1",
                    "candidate_key": "B",
                    "baseline_rank": 2,
                    "prefusion_rank": 2,
                },
                {
                    "molecule_id": "m1",
                    "candidate_key": "C",
                    "baseline_rank": 3,
                    "prefusion_rank": 1,
                },
            ]
        )
        result = apply_rank_mode(frame, "prefusion")
        self.assertEqual(result["rank"].tolist(), [99.0, 2.0, 1.0])
        self.assertEqual(result["ranker_score"].tolist(), [-99.0, -2.0, -1.0])
        self.assertEqual(result["score_gap"].tolist(), [98.0, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
