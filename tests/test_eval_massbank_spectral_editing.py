import numpy as np
import pandas as pd
import unittest

from scripts.eval_massbank_spectral_editing import (
    prepare_gallery,
    select_spectral_parents,
)


class MassBankSpectralParentTest(unittest.TestCase):
    def test_excludes_query_key_and_orders_by_spectrum_cosine(self):
        gallery = pd.DataFrame(
            [
                {
                    "key14": "P1",
                    "smiles": "CCO",
                    "formula": "C2H6O",
                    "neutral_mass": 46.0,
                    "ms2_mzs": np.asarray([100.0]),
                    "ms2_it": np.asarray([1.0]),
                },
                {
                    "key14": "P2",
                    "smiles": "c1ccccc1",
                    "formula": "C6H6",
                    "neutral_mass": 78.0,
                    "ms2_mzs": np.asarray([100.0, 200.0]),
                    "ms2_it": np.asarray([0.1, 1.0]),
                },
                {
                    "key14": "QUERY",
                    "smiles": "Oc1ccccc1",
                    "formula": "C6H6O",
                    "neutral_mass": 94.0,
                    "ms2_mzs": np.asarray([100.0, 200.0]),
                    "ms2_it": np.asarray([0.1, 1.0]),
                },
            ]
        )
        query = pd.Series(
            {
                "key14": "QUERY",
                "smiles": "Oc1ccccc1",
                "ms2_mzs": np.asarray([100.0, 200.0]),
                "ms2_it": np.asarray([0.1, 1.0]),
            }
        )

        parents = select_spectral_parents(
            gallery,
            query,
            parents=2,
        )

        self.assertEqual(parents["key14"].tolist()[0], "P2")
        self.assertNotIn("QUERY", parents["key14"].tolist())
        self.assertEqual(len(parents), 2)

    def test_prepare_gallery_excludes_the_query_source_and_metric_keys(self):
        gallery = pd.DataFrame(
            [
                {
                    "key14": "RAW_ALIAS",
                    "smiles": "Oc1ccccc1",
                    "formula": "C6H6O",
                    "neutral_mass": 94.0,
                },
                {
                    "key14": "PARENT",
                    "smiles": "c1ccccc1",
                    "formula": "C6H6",
                    "neutral_mass": 78.0,
                },
            ]
        )
        query = pd.DataFrame(
            [
                {
                    "key14": "ISWSIDIOOBJBQZ",
                    "source_key14": "RAW_ALIAS",
                    "smiles": "Oc1ccccc1",
                }
            ]
        )

        prepared = prepare_gallery(gallery, query)

        self.assertEqual(prepared["key14"].tolist(), ["PARENT"])

    def test_parent_selection_skips_a_metric_identity_collision(self):
        gallery = pd.DataFrame(
            [
                {
                    "key14": "COLLISION",
                    "smiles": "Oc1ccccc1",
                    "formula": "C6H6O",
                    "neutral_mass": 94.0,
                    "ms2_mzs": np.asarray([50.0, 60.0]),
                    "ms2_it": np.asarray([1.0, 1.0]),
                },
                {
                    "key14": "PARENT",
                    "smiles": "c1ccccc1",
                    "formula": "C6H6",
                    "neutral_mass": 78.0,
                    "ms2_mzs": np.asarray([50.0, 70.0]),
                    "ms2_it": np.asarray([1.0, 1.0]),
                },
            ]
        )
        query = pd.Series(
            {
                "key14": "QUERY_METRIC",
                "source_key14": "RAW_ALIAS",
                "smiles": "Oc1ccccc1",
                "ms2_mzs": np.asarray([50.0, 60.0]),
                "ms2_it": np.asarray([1.0, 1.0]),
            }
        )

        parents = select_spectral_parents(gallery, query, parents=2)

        self.assertNotIn("COLLISION", parents["key14"].tolist())
        self.assertEqual(parents["key14"].tolist(), ["PARENT"])


if __name__ == "__main__":
    unittest.main()
