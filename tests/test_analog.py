from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd

from src.casmi.analog import (
    binary_tanimoto,
    bin_spectrum,
    build_spectrum_lookup,
    rerank_parent_candidates,
)


class SpectralRerankTest(unittest.TestCase):
    def test_helpers_import_without_scipy(self):
        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; sys.modules['scipy'] = None; "
            "from src.casmi.analog import build_spectrum_lookup; "
            "print('ok')"
        )

        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")

    def test_build_spectrum_lookup_groups_rows_and_caps_spectra(self):
        frame = pd.DataFrame(
            {
                "key": ["A", "A", "A", "B"],
                "mz": [
                    np.asarray([100.0], dtype=np.float32),
                    np.asarray([200.0], dtype=np.float32),
                    np.asarray([300.0], dtype=np.float32),
                    np.asarray([400.0], dtype=np.float32),
                ],
                "intensity": [
                    np.asarray([1.0], dtype=np.float32),
                    np.asarray([2.0], dtype=np.float32),
                    np.asarray([3.0], dtype=np.float32),
                    np.asarray([4.0], dtype=np.float32),
                ],
            }
        )

        lookup = build_spectrum_lookup(
            frame,
            key_column="key",
            mz_column="mz",
            intensity_column="intensity",
            max_spectra=2,
        )

        self.assertEqual(set(lookup), {"A", "B"})
        self.assertEqual(len(lookup["A"]), 2)
        self.assertEqual(len(lookup["B"]), 1)

    def test_spectral_cosine_promotes_matching_parent(self):
        query = bin_spectrum([100.0, 200.0], [1.0, 1.0])
        lookup = {
            "A": (bin_spectrum([300.0], [1.0]),),
            "B": (bin_spectrum([100.0, 200.0], [1.0, 1.0]),),
            "C": (bin_spectrum([400.0], [1.0]),),
        }

        indices, scores = rerank_parent_candidates(
            parent_indices=np.asarray([0, 1, 2], dtype=np.int64),
            parent_scores=np.asarray([0.9, 0.8, 0.7], dtype=np.float64),
            query_spectra=(query,),
            gallery_keys=["A", "B", "C"],
            spectrum_lookup=lookup,
            top_k=2,
            spectral_weight=0.5,
        )

        np.testing.assert_array_equal(indices, [1, 0])
        np.testing.assert_allclose(scores, [0.9, 0.45])

    def test_spectral_rerank_keeps_embedding_order_without_query_spectra(self):
        indices, scores = rerank_parent_candidates(
            parent_indices=np.asarray([2, 0, 1], dtype=np.int64),
            parent_scores=np.asarray([0.7, 0.9, 0.8], dtype=np.float64),
            query_spectra=(),
            gallery_keys=["A", "B", "C"],
            spectrum_lookup={},
            top_k=2,
            spectral_weight=0.5,
        )

        np.testing.assert_array_equal(indices, [2, 0])
        np.testing.assert_allclose(scores, [0.7, 0.9])

    def test_fingerprint_scores_can_promote_a_parent_without_spectra(self):
        indices, scores = rerank_parent_candidates(
            parent_indices=np.asarray([0, 1, 2], dtype=np.int64),
            parent_scores=np.asarray([0.9, 0.8, 0.7], dtype=np.float64),
            query_spectra=(),
            gallery_keys=["A", "B", "C"],
            spectrum_lookup={},
            top_k=2,
            spectral_weight=0.0,
            fingerprint_scores=np.asarray([0.1, 1.0, 0.2], dtype=np.float64),
            fingerprint_weight=1.0,
        )

        np.testing.assert_array_equal(indices, [1, 2])
        np.testing.assert_allclose(scores, [1.0, 0.2])

    def test_binary_tanimoto_handles_exact_and_disjoint_vectors(self):
        first = np.asarray([1, 1, 0, 0], dtype=np.uint8)
        second = np.asarray([0, 1, 1, 0], dtype=np.uint8)

        self.assertEqual(binary_tanimoto(first, first), 1.0)
        self.assertAlmostEqual(binary_tanimoto(first, second), 1 / 3)


if __name__ == "__main__":
    unittest.main()
