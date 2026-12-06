import unittest

import pandas as pd

from scripts.eval_c3_external_fragment_channel import (
    _insert_after_leader,
    _mass_match,
    _spectrum,
    canonical_formula,
)


class ExternalFragmentChannelTest(unittest.TestCase):
    def test_charge_formula_is_normalized_to_neutral_formula(self):
        self.assertEqual(canonical_formula("C15H11O4+"), "C15H10O4")
        self.assertEqual(canonical_formula("C19H27NaO5S"), "C19H27NaO5S")

    def test_mass_match_accepts_neutral_or_precursor_ion(self):
        self.assertTrue(_mass_match(254.0579, 254.0579, 255.0651, 10.0))
        self.assertTrue(_mass_match(255.0651, 254.0579, 255.0651, 10.0))
        self.assertFalse(_mass_match(300.0, 254.0579, 255.0651, 10.0))

    def test_insertion_never_moves_the_leader(self):
        baseline = [
            {"candidate_key": "leader", "smiles": "CCO"},
            {"candidate_key": "base1", "smiles": "CCN"},
            {"candidate_key": "base2", "smiles": "CCC"},
        ]
        selected = [{"candidate_key": "new", "smiles": "CC"}]

        output = _insert_after_leader(baseline, selected)

        self.assertEqual(
            [candidate["candidate_key"] for candidate in output],
            ["leader", "new", "base1", "base2"],
        )

    def test_aligned_timstof_columns_are_accepted(self):
        row = pd.Series(
            {
                "mz": [50.0, 75.5],
                "intensity": [1.0, 0.25],
                "precursor_mz": 151.2,
                "adduct": "[M+H]+",
            }
        )

        spectrum = _spectrum(row)

        self.assertEqual(spectrum["mz"].tolist(), [50.0, 75.5])
        self.assertEqual(spectrum["it"].tolist(), [1.0, 0.25])
        self.assertEqual(spectrum["prec"], 151.2)
        self.assertEqual(spectrum["adduct"], "[M+H]+")
        self.assertEqual(spectrum["mode"], 1)


if __name__ == "__main__":
    unittest.main()
