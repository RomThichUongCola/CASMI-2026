import unittest

from src.casmi.chem import monoisotopic_mass
from src.casmi.tail_injection import standardized_key14
from scripts.eval_c3_tail_injection import evaluate_tail_reports


class TailInjectionReportTest(unittest.TestCase):
    def test_tail_injection_recovers_new_target_in_tail(self):
        target = standardized_key14("CCF")
        base = {
            "rows": [
                {
                    "key": "q1",
                    "metric_key": target,
                    "neutral_mass": monoisotopic_mass("C2H5F"),
                    "generated_top25": [
                        {"key": "raw-a", "smiles": "CCO", "score": 0.9},
                        {"key": "raw-b", "smiles": "CCN", "score": 0.8},
                    ],
                }
            ]
        }
        expanded = {"rows": []}
        donor = {
            "rows": [
                {
                    "key": "q1",
                    "metric_key": target,
                    "neutral_mass": monoisotopic_mass("C2H5F"),
                    "generated_top25": [
                        {"key": "raw-c", "smiles": "CCF", "score": 0.7},
                    ],
                }
            ]
        }

        result = evaluate_tail_reports(
            base,
            expanded,
            [donor],
            preserve_top=1,
            tail_size=1,
            ppm=1_000_000.0,
            donor_weight=1.0,
            n_boot=200,
        )

        self.assertEqual(result["baseline"]["covered"], 0)
        self.assertEqual(result["treatment"]["covered"], 1)
        self.assertEqual(result["rows"][0]["rank_baseline"], None)
        self.assertEqual(result["rows"][0]["rank_treatment"], 2)
        self.assertEqual(result["audit"]["frozen"], 1)

    def test_short_baseline_prefix_can_be_extended_without_being_changed(self):
        target = standardized_key14("CCF")
        base = {
            "rows": [
                {
                    "key": "q1",
                    "metric_key": target,
                    "neutral_mass": monoisotopic_mass("C2H5F"),
                    "generated_top25": [
                        {"key": "raw-a", "smiles": "CCO", "score": 0.9},
                    ],
                }
            ]
        }
        donor = {
            "rows": [
                {
                    "key": "q1",
                    "metric_key": target,
                    "neutral_mass": monoisotopic_mass("C2H5F"),
                    "generated_top25": [
                        {"key": "raw-c", "smiles": "CCF", "score": 0.7},
                    ],
                }
            ]
        }

        result = evaluate_tail_reports(
            base,
            {"rows": []},
            [donor],
            preserve_top=19,
            tail_size=6,
            ppm=1_000_000.0,
            donor_weight=1.0,
            n_boot=200,
        )

        self.assertEqual(result["audit"]["prefix_changed"], 0)
        self.assertEqual(result["audit"]["new_hits"], 1)


if __name__ == "__main__":
    unittest.main()
