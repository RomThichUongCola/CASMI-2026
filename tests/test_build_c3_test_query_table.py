import unittest

import numpy as np
import pandas as pd

from scripts.build_c3_test_query_table import aggregate_test_queries


class BuildC3TestQueryTableTest(unittest.TestCase):
    def test_aggregates_one_query_per_molecule_without_truth_labels(self):
        frame = pd.DataFrame(
            {
                "molecule_id": ["m1", "m1", "m2"],
                "precursor_mz": [101.007276, 101.007276, 201.007276],
                "adduct": ["[M+H]+", "[M+H]+", "[M+H]+"],
                "ms2_mzs": [
                    np.asarray([50.0, 75.0]),
                    np.asarray([25.0]),
                    np.asarray([100.0]),
                ],
                "ms2_normalized_intensities": [
                    np.asarray([1.0, 0.2]),
                    np.asarray([1.0]),
                    np.asarray([1.0]),
                ],
            }
        )
        embeddings = np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ],
            dtype=np.float32,
        )

        queries, audit = aggregate_test_queries(frame, embeddings)

        self.assertEqual(queries["molecule_id"].tolist(), ["m1", "m2"])
        self.assertEqual(queries["n_spectra"].tolist(), [2, 1])
        self.assertAlmostEqual(
            queries.loc[0, "neutral_mass"],
            100.0,
            delta=1e-5,
        )
        self.assertEqual(len(queries.loc[0, "ms2_mzs"]), 2)
        self.assertEqual(audit["molecules"], 2)
        self.assertEqual(audit["supported_spectra"], 3)

    def test_rejects_embedding_row_mismatch(self):
        frame = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "precursor_mz": [101.007276],
                "adduct": ["[M+H]+"],
                "ms2_mzs": [np.asarray([50.0])],
                "ms2_normalized_intensities": [np.asarray([1.0])],
            }
        )

        with self.assertRaises(ValueError):
            aggregate_test_queries(
                frame,
                np.zeros((2, 4), dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main()
