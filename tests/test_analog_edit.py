import unittest

from src.casmi.analog_edit import derive_analogs, matching_edit_combinations
from src.casmi.chem import monoisotopic_mass


class AnalogEditTest(unittest.TestCase):
    def test_hydroxylates_benzene_to_phenol(self):
        candidates = derive_analogs(
            "c1ccccc1",
            monoisotopic_mass("C6H6O"),
            tol_da=0.004,
            max_steps=1,
            target_formula="C6H6O",
        )

        self.assertIn("Oc1ccccc1", {candidate.smiles for candidate in candidates})

    def test_two_step_edit_builds_anisole_from_benzene(self):
        candidates = derive_analogs(
            "c1ccccc1",
            monoisotopic_mass("C7H8O"),
            tol_da=0.004,
            max_steps=2,
            target_formula="C7H8O",
        )

        self.assertIn("COc1ccccc1", {candidate.smiles for candidate in candidates})

    def test_demethylates_anisole_to_phenol(self):
        candidates = derive_analogs(
            "COc1ccccc1",
            monoisotopic_mass("C6H6O"),
            tol_da=0.004,
            max_steps=1,
            target_formula="C6H6O",
        )

        self.assertIn("Oc1ccccc1", {candidate.smiles for candidate in candidates})

    def test_exact_formula_filter_rejects_mass_matched_product(self):
        candidates = derive_analogs(
            "c1ccccc1",
            monoisotopic_mass("C6H6O"),
            tol_da=0.004,
            max_steps=1,
            target_formula="C7H8O",
        )

        self.assertEqual(candidates, [])

    def test_invalid_parent_returns_no_candidates(self):
        self.assertEqual(
            derive_analogs(
                "not-a-smiles",
                100.0,
                tol_da=0.004,
                max_steps=1,
            ),
            [],
        )

    def test_candidates_are_unique_and_honor_cap(self):
        candidates = derive_analogs(
            "c1ccccc1O",
            monoisotopic_mass("C7H8O"),
            tol_da=0.004,
            max_steps=1,
            max_candidates=2,
        )

        smiles = [candidate.smiles for candidate in candidates]
        self.assertEqual(len(smiles), 2)
        self.assertEqual(len(smiles), len(set(smiles)))
        self.assertTrue(all(candidate.steps == 1 for candidate in candidates))

    def test_matching_combinations_uses_monoisotopic_delta(self):
        matches = matching_edit_combinations(
            monoisotopic_mass("O"),
            tol_da=0.0001,
            max_steps=1,
        )

        names = {names for names, _ in matches}
        self.assertIn(("hydroxyl_arom",), names)
        self.assertIn(("hydroxyl_aliph",), names)


if __name__ == "__main__":
    unittest.main()
