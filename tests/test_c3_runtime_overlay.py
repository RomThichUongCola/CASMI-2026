import unittest

import pandas as pd

from src.casmi.c3_runtime_overlay import apply_report


def _report(candidates, neutral_mass=46.041864812):
    return {
        "rows": [
            {
                "key": "m1",
                "neutral_mass": neutral_mass,
                "generated_top25": [
                    {
                        "key": "ignored-report-key",
                        "smiles": smiles,
                    }
                    for smiles in candidates
                ],
            }
        ]
    }


class C3RuntimeOverlayTest(unittest.TestCase):
    def test_weak_library_row_gets_candidate_after_protected_leader(self):
        submission = pd.DataFrame(
            {"molecule_id": ["m1"], "smiles": ["CC"]}
        )

        revised, audit = apply_report(
            submission,
            _report(["CCO", "CCN"]),
            library_scores={"m1": 0.2},
        )

        values = revised.loc[0, "smiles"].split(";")
        self.assertEqual(values[0], "CC")
        self.assertIn("CCO", values)
        self.assertEqual(audit[0]["status"], "changed")
        self.assertGreaterEqual(audit[0]["new_keys"], 1)

    def test_strong_library_row_is_unchanged(self):
        submission = pd.DataFrame(
            {"molecule_id": ["m1"], "smiles": ["CC"]}
        )

        revised, audit = apply_report(
            submission,
            _report(["CCO"]),
            library_scores={"m1": 0.95},
        )

        self.assertEqual(revised.loc[0, "smiles"], "CC")
        self.assertEqual(audit[0]["status"], "library_gate")

    def test_wrong_mass_candidate_is_rejected(self):
        submission = pd.DataFrame(
            {"molecule_id": ["m1"], "smiles": ["CC"]}
        )

        revised, audit = apply_report(
            submission,
            _report(["CCCCCCCCCCCCCCCCCC"]),
            library_scores={"m1": 0.2},
        )

        self.assertEqual(revised.loc[0, "smiles"], "CC")
        self.assertEqual(audit[0]["rejected_mass"], 1)

    def test_unparseable_candidate_is_rejected(self):
        submission = pd.DataFrame(
            {"molecule_id": ["m1"], "smiles": ["CC"]}
        )

        revised, audit = apply_report(
            submission,
            _report(["not-a-smiles"]),
            library_scores={"m1": 0.2},
        )

        self.assertEqual(revised.loc[0, "smiles"], "CC")
        self.assertEqual(audit[0]["rejected_identity"], 1)

    def test_missing_report_row_is_a_noop(self):
        submission = pd.DataFrame(
            {"molecule_id": ["m1"], "smiles": ["CC"]}
        )

        revised, audit = apply_report(
            submission,
            {"rows": []},
            library_scores={"m1": 0.2},
        )

        self.assertEqual(revised.loc[0, "smiles"], "CC")
        self.assertEqual(audit[0]["status"], "no_channel")

    def test_output_has_unique_metric_identities_and_valid_contract(self):
        submission = pd.DataFrame(
            {"molecule_id": ["m1"], "smiles": ["CC;CCC"]}
        )

        revised, _audit = apply_report(
            submission,
            _report(["CCO", "OCC", "CCN"]),
            library_scores={"m1": 0.2},
        )

        values = revised.loc[0, "smiles"].split(";")
        self.assertTrue(1 <= len(values) <= 25)
        self.assertEqual(values[0], "CC")
        self.assertEqual(values.count("CCO") + values.count("OCC"), 1)


if __name__ == "__main__":
    unittest.main()
