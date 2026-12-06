import unittest

import pandas as pd

from scripts.build_massbank_class3_split import (
    build_coverage,
    canonicalize_selected_queries,
    select_deterministic_queries,
)


class MassBankClass3SplitTest(unittest.TestCase):
    def test_excludes_keys_and_keeps_one_highest_peak_spectrum(self):
        frame = pd.DataFrame(
            [
                {
                    "key14": "AAA",
                    "accession": "MSBNK-A-1",
                    "n_peaks": 5,
                    "ms2_mzs": [50.0],
                    "ms2_it": [1.0],
                },
                {
                    "key14": "AAA",
                    "accession": "MSBNK-A-2",
                    "n_peaks": 9,
                    "ms2_mzs": [60.0],
                    "ms2_it": [2.0],
                },
                {
                    "key14": "BBB",
                    "accession": "MSBNK-B-1",
                    "n_peaks": 20,
                    "ms2_mzs": [70.0],
                    "ms2_it": [3.0],
                },
                {
                    "key14": "CCC",
                    "accession": "MSBNK-C-1",
                    "n_peaks": 7,
                    "ms2_mzs": [80.0],
                    "ms2_it": [4.0],
                },
            ]
        )

        first = select_deterministic_queries(
            frame,
            excluded_keys={"BBB"},
            count=2,
            seed=17,
        )
        second = select_deterministic_queries(
            frame,
            excluded_keys={"BBB"},
            count=2,
            seed=17,
        )

        self.assertEqual(first["key14"].tolist(), second["key14"].tolist())
        self.assertEqual(first["key14"].nunique(), len(first))
        self.assertNotIn("BBB", set(first["key14"]))
        selected_aaa = first.loc[first["key14"].eq("AAA")].iloc[0]
        self.assertEqual(selected_aaa["accession"], "MSBNK-A-2")
        self.assertEqual(selected_aaa["n_peaks"], 9)

    def test_coverage_keeps_split_keys_disjoint(self):
        coverage = build_coverage(
            gallery_keys={"AAA", "CCC", "DDD"},
            query_keys={"AAA", "BBB"},
        )

        self.assertEqual(coverage["query_keys"], ["AAA", "BBB"])
        self.assertEqual(coverage["gallery_keys"], ["CCC", "DDD"])

    def test_rejects_a_count_larger_than_the_eligible_keys(self):
        frame = pd.DataFrame(
            [
                {
                    "key14": "AAA",
                    "accession": "MSBNK-A-1",
                    "n_peaks": 5,
                    "ms2_mzs": [50.0],
                    "ms2_it": [1.0],
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "eligible"):
            select_deterministic_queries(
                frame,
                excluded_keys=set(),
                count=2,
                seed=17,
            )

    def test_selected_query_gets_metric_key_formula_and_neutral_mass(self):
        selected = pd.DataFrame(
            [
                {
                    "key14": "RAW_PHENOL",
                    "accession": "MSBNK-Eawag-1",
                    "smiles": "Oc1ccccc1",
                    "formula": "C6H6O",
                    "precursor_mz": 95.04914,
                    "adduct": "[M+H]+",
                    "n_peaks": 7,
                    "ms2_mzs": [50.0],
                    "ms2_it": [1.0],
                }
            ]
        )

        result = canonicalize_selected_queries(selected)

        self.assertEqual(result.loc[0, "source_key14"], "RAW_PHENOL")
        self.assertEqual(result.loc[0, "key14"], "ISWSIDIOOBJBQZ")
        self.assertEqual(result.loc[0, "formula"], "C6H6O")
        self.assertAlmostEqual(result.loc[0, "neutral_mass"], 94.04186, places=4)


if __name__ == "__main__":
    unittest.main()
