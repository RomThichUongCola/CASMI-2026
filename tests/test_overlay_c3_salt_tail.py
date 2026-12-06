import importlib.util
from pathlib import Path
import unittest

import pandas as pd

from src.casmi.chem import monoisotopic_mass
from src.casmi.salt_injection import standardized_key14


def _load_overlay():
    path = (
        Path(__file__).resolve().parents[1]
        / "kaggle"
        / "overlays"
        / "c3_salt_tail.py"
    )
    spec = importlib.util.spec_from_file_location("c3_salt_tail", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class C3SaltTailOverlayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.overlay = _load_overlay()

    def test_updates_only_tail_and_preserves_prefix(self):
        smiles = [f"{'C' * (index + 1)}" for index in range(25)]
        submission = pd.DataFrame(
            [{"molecule_id": "m1", "smiles": ";".join(smiles)}]
        )
        salt_mass = monoisotopic_mass("C2H5NaO")
        salts = pd.DataFrame(
            [
                {
                    "candidate_key": standardized_key14("[Na+].CC[O-]"),
                    "smiles": "[Na+].CC[O-]",
                    "formula": "C2H5NaO",
                    "exact_mass": salt_mass,
                }
            ]
        )

        result, audit = self.overlay.apply_c3_salt_tail(
            submission,
            {"m1": salt_mass},
            salts,
            preserve_top=19,
            max_candidates=2,
            ppm=3.0,
        )

        revised = result.loc[0, "smiles"].split(";")
        self.assertEqual(revised[:19], smiles[:19])
        self.assertEqual(revised[19], "[Na+].CC[O-]")
        self.assertEqual(len(revised), 25)
        self.assertEqual(audit["changed_molecules"], 1)
        self.assertEqual(audit["injected"], 1)
        self.assertEqual(audit["prefix_changed"], 0)

    def test_unknown_query_mass_is_a_noop(self):
        submission = pd.DataFrame(
            [{"molecule_id": "m1", "smiles": "CCO;CCN"}]
        )
        salts = pd.DataFrame(
            [
                {
                    "candidate_key": standardized_key14("[Na+].CC[O-]"),
                    "smiles": "[Na+].CC[O-]",
                    "formula": "C2H5NaO",
                    "exact_mass": monoisotopic_mass("C2H5NaO"),
                }
            ]
        )

        result, audit = self.overlay.apply_c3_salt_tail(
            submission,
            {},
            salts,
        )

        self.assertEqual(result.to_dict("records"), submission.to_dict("records"))
        self.assertEqual(audit["changed_molecules"], 0)

    def test_candidate_outside_three_ppm_is_not_inserted(self):
        submission = pd.DataFrame(
            [{"molecule_id": "m1", "smiles": "CCO;CCN"}]
        )
        target = monoisotopic_mass("C2H6O")
        salts = pd.DataFrame(
            [
                {
                    "candidate_key": standardized_key14("[Na+].CC[O-]"),
                    "smiles": "[Na+].CC[O-]",
                    "formula": "C2H5NaO",
                    "exact_mass": monoisotopic_mass("C2H5NaO"),
                }
            ]
        )

        result, audit = self.overlay.apply_c3_salt_tail(
            submission,
            {"m1": target},
            salts,
            ppm=3.0,
        )

        self.assertEqual(result.to_dict("records"), submission.to_dict("records"))
        self.assertEqual(audit["eligible"], 0)

    def test_nonisomerically_redundant_salt_is_deduplicated(self):
        submission = pd.DataFrame(
            [{"molecule_id": "m1", "smiles": "CCO;[Na+].CC[O-]"}]
        )
        target = monoisotopic_mass("C2H5NaO")
        salts = pd.DataFrame(
            [
                {
                    "candidate_key": standardized_key14("[Na+].CC[O-]"),
                    "smiles": "[Na+].CC[O-]",
                    "formula": "C2H5NaO",
                    "exact_mass": target,
                }
            ]
        )

        result, audit = self.overlay.apply_c3_salt_tail(
            submission,
            {"m1": target},
            salts,
            preserve_top=1,
            ppm=3.0,
        )

        self.assertEqual(result.to_dict("records"), submission.to_dict("records"))
        self.assertEqual(audit["deduplicated"], 1)


if __name__ == "__main__":
    unittest.main()
