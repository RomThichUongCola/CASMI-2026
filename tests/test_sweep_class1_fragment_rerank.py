import unittest
from unittest.mock import patch

import numpy as np

from scripts.sweep_class1_fragment_rerank import (
    evaluate_fragment_settings,
    fragment_scores_for_leader_group,
)


class TestFragmentScoresForLeaderGroup(unittest.TestCase):
    def test_scores_only_valid_candidates_with_leader_formula(self):
        spectra = [{"mz": np.array([100.0]), "it": np.array([1.0])}]
        top_keys = ["A", "B", "C", "D"]
        formulas = {"A": "C10", "B": "C10", "C": "C11", "D": "C10"}
        smiles = {"A": "CC", "B": "CCC", "D": "CCCC"}

        with patch(
            "scripts.sweep_class1_fragment_rerank.frag_rescore.score_molecule",
            return_value=[0.2, 0.8, 0.5],
        ) as score:
            result = fragment_scores_for_leader_group(
                spectra,
                top_keys,
                formulas,
                smiles,
                cache={},
            )

        self.assertEqual(result, {"A": 0.2, "B": 0.8, "D": 0.5})
        self.assertEqual(score.call_args.args[1], ["CC", "CCC", "CCCC"])


class TestEvaluateFragmentSettings(unittest.TestCase):
    def setUp(self):
        self.records = [
            {
                "truth_key": "T",
                "top_keys": ["A", "T", "B"],
                "key_to_formula": {"A": "C10", "T": "C10", "B": "C11"},
                "fragment_scores": {"A": 0.1, "T": 0.9},
            },
            {
                "truth_key": "X",
                "top_keys": ["X", "Y", "Z"],
                "key_to_formula": {"X": "C12", "Y": "C12", "Z": "C13"},
                "fragment_scores": {"X": 0.1, "Y": 0.9},
            },
        ]

    def test_reports_fixed_and_broken_top1_cases(self):
        result = evaluate_fragment_settings(
            self.records,
            weight=1.0,
            top_k=3,
            freeze_top1=False,
        )

        self.assertEqual(result["fixed_top1"], 1)
        self.assertEqual(result["broken_top1"], 1)
        self.assertEqual(result["top1"], 0.5)
        self.assertEqual(result["mrr_at_25"], 0.75)

    def test_freezing_top1_only_prevents_breaking(self):
        result = evaluate_fragment_settings(
            self.records,
            weight=1.0,
            top_k=3,
            freeze_top1=True,
        )

        self.assertEqual(result["fixed_top1"], 0)
        self.assertEqual(result["broken_top1"], 0)
        self.assertEqual(result["top1"], 0.5)
        self.assertEqual(result["mrr_at_25"], 0.75)


if __name__ == "__main__":
    unittest.main()
