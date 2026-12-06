import unittest

import pandas as pd

from src.casmi.chem import monoisotopic_mass
from src.casmi.salt_injection import standardized_key14
from scripts.eval_c3_salt_injection import (
    evaluate_frozen_proxy,
    evaluate_report_pair,
)


class SaltInjectionEvaluationTest(unittest.TestCase):
    def test_report_pair_recovers_sodium_salt_truth_in_tail(self):
        target_smiles = "[Na+].CC[O-]"
        target = standardized_key14(target_smiles)
        target_mass = monoisotopic_mass("C2H5NaO")
        base = {
            "rows": [
                {
                    "key": "q1",
                    "metric_key": target,
                    "neutral_mass": target_mass,
                    "generated_top25": [
                        {"key": standardized_key14("CCO"), "smiles": "CCO", "score": 0.9},
                        {"key": standardized_key14("CCN"), "smiles": "CCN", "score": 0.8},
                    ],
                }
            ]
        }
        expanded = {
            "rows": [
                {
                    "key": "q1",
                    "metric_key": target,
                    "neutral_mass": target_mass,
                    "generated_top25": [],
                }
            ]
        }
        salt_pool = pd.DataFrame(
            [
                {
                    "candidate_key": target,
                    "smiles": target_smiles,
                    "formula": "C2H5NaO",
                    "exact_mass": target_mass,
                }
            ]
        )

        result = evaluate_report_pair(
            base,
            expanded,
            salt_pool,
            preserve_top=2,
            max_candidates=2,
            ppm=3.0,
            n_boot=200,
        )

        self.assertEqual(result["baseline"]["covered"], 0)
        self.assertEqual(result["treatment"]["covered"], 1)
        self.assertEqual(result["new_hits"], 1)
        self.assertEqual(result["lost_hits"], 0)
        self.assertEqual(result["prefix_changed"], 0)
        self.assertEqual(result["rows"][0]["rank_treatment"], 3)

    def test_frozen_proxy_is_unchanged_without_an_eligible_salt(self):
        evidence = pd.DataFrame(
            [
                {
                    "molecule_id": "c3p000",
                    "candidate_key": standardized_key14("CCO"),
                    "smiles": "CCO",
                    "baseline_rank": 1,
                    "rrf_score": 0.9,
                },
                {
                    "molecule_id": "c3p000",
                    "candidate_key": standardized_key14("CCN"),
                    "smiles": "CCN",
                    "baseline_rank": 2,
                    "rrf_score": 0.8,
                },
            ]
        )
        proxy = pd.DataFrame(
            [
                {
                    "key14": standardized_key14("CCO"),
                    "neutral_mass": monoisotopic_mass("C2H6O"),
                }
            ]
        )
        salt_pool = pd.DataFrame(
            [
                {
                    "candidate_key": standardized_key14("[Na+].CC[O-]"),
                    "smiles": "[Na+].CC[O-]",
                    "formula": "C2H5NaO",
                    "exact_mass": monoisotopic_mass("C2H5NaO"),
                }
            ]
        )

        result = evaluate_frozen_proxy(
            evidence,
            proxy,
            salt_pool,
            preserve_top=1,
            max_candidates=2,
            ppm=3.0,
            n_boot=200,
        )

        self.assertEqual(result["baseline"]["mrr"], 1.0)
        self.assertEqual(result["treatment"]["mrr"], 1.0)
        self.assertEqual(result["salt_queries"], 0)
        self.assertEqual(result["new_hits"], 0)
        self.assertEqual(result["lost_hits"], 0)


if __name__ == "__main__":
    unittest.main()
