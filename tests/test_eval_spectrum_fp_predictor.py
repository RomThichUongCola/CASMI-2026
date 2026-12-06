import unittest

import numpy as np

from scripts.eval_spectrum_fp_predictor import fingerprint_quality


class SpectrumFingerprintEvalTest(unittest.TestCase):
    def test_fingerprint_quality_is_one_for_exact_binary_match(self):
        probabilities = np.asarray([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        targets = np.asarray([[1, 0, 1], [0, 1, 0]], dtype=np.uint8)

        result = fingerprint_quality(probabilities, targets)

        self.assertEqual(result["valid_rows"], 2)
        self.assertEqual(result["binary_tanimoto_median"], 1.0)
        self.assertEqual(result["soft_tanimoto_median"], 1.0)


if __name__ == "__main__":
    unittest.main()
