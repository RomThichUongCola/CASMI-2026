import unittest

import numpy as np

from scripts.diagnose_dreams_retrieval import top_k_cosine


class RetrievalTest(unittest.TestCase):
    def test_top_k_cosine_handles_scale_and_multiple_chunks(self):
        corpus = np.asarray(
            [
                [1.0, 0.0],
                [10.0, 1.0],
                [0.0, 4.0],
            ],
            dtype=np.float16,
        )
        queries = np.asarray([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)

        scores, indices = top_k_cosine(
            queries, corpus, k=2, chunk_size=1
        )

        np.testing.assert_array_equal(indices, [[0, 1], [2, 1]])
        self.assertAlmostEqual(scores[0, 0], 1.0, places=6)
        self.assertAlmostEqual(scores[1, 0], 1.0, places=6)

    def test_top_k_cosine_rejects_invalid_k(self):
        with self.assertRaisesRegex(ValueError, "k"):
            top_k_cosine(np.ones((1, 2)), np.ones((3, 2)), k=4)


if __name__ == "__main__":
    unittest.main()
