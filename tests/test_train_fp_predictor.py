import unittest

import pandas as pd
import torch

from scripts.train_fp_predictor import (
    FingerprintPredictor,
    exclude_holdout_rows,
    soft_tanimoto,
)


class FingerprintPredictorTest(unittest.TestCase):
    def test_model_returns_one_logit_per_fingerprint_bit(self):
        model = FingerprintPredictor(
            embedding_dim=16,
            hidden_dim=32,
            fp_bits=64,
        )

        logits = model(torch.randn(3, 16))

        self.assertEqual(tuple(logits.shape), (3, 64))

    def test_soft_tanimoto_matches_hand_calculation(self):
        probabilities = torch.tensor([[1.0, 1.0, 0.0]])
        targets = torch.tensor([[1.0, 0.0, 1.0]])

        score = soft_tanimoto(probabilities, targets)

        self.assertAlmostEqual(float(score[0]), 1.0 / 3.0, places=6)

    def test_exclude_holdout_rows_returns_only_training_keys(self):
        frame = pd.DataFrame(
            {
                "key": ["TRAIN1", "HOLDOUT0", "TRAIN2", "HOLDOUT1"],
                "smiles": ["C", "CC", "CCC", "CCCC"],
            }
        )

        result = exclude_holdout_rows(
            frame,
            holdout_keys={"HOLDOUT0", "HOLDOUT1"},
        )

        self.assertEqual(result["key"].tolist(), ["TRAIN1", "TRAIN2"])


if __name__ == "__main__":
    unittest.main()
