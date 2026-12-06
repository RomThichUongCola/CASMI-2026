import unittest

from src.casmi.chem import monoisotopic_mass
from src.casmi.salt_injection import inject_sodium_salts, standardized_key14


def candidate(smiles: str, *, formula: str | None = None, **extra):
    payload = {
        "key": standardized_key14(smiles),
        "smiles": smiles,
        "formula": formula,
    }
    payload.update(extra)
    return payload


class SodiumSaltInjectionTest(unittest.TestCase):
    def test_adds_one_sodium_candidate_within_three_ppm_and_freezes_prefix(self):
        base = [
            candidate("CCO"),
            candidate("CCN"),
            candidate("CCCl"),
        ]
        sodium = candidate(
            "[Na+].CC[O-]",
            formula="C2H5NaO",
            exact_mass=monoisotopic_mass("C2H5NaO"),
        )

        result, audit = inject_sodium_salts(
            base,
            [sodium],
            target_mass=monoisotopic_mass("C2H5NaO") + 1.0e-6,
            preserve_top=2,
            max_candidates=2,
            ppm=3.0,
        )

        self.assertEqual([item["smiles"] for item in result[:2]], ["CCO", "CCN"])
        self.assertEqual(result[2]["smiles"], "[Na+].CC[O-]")
        self.assertEqual(audit["injected"], 1)
        self.assertEqual(audit["prefix_changed"], 0)
        self.assertEqual(len(result), 4)

    def test_rejects_candidate_outside_three_ppm(self):
        base = [candidate("CCO")]
        sodium = candidate(
            "[Na+].CC[O-]",
            formula="C2H5NaO",
            exact_mass=monoisotopic_mass("C2H5NaO"),
        )

        result, audit = inject_sodium_salts(
            base,
            [sodium],
            target_mass=monoisotopic_mass("C2H5NaO") + 0.01,
            preserve_top=1,
            ppm=3.0,
        )

        self.assertEqual(result, base)
        self.assertEqual(audit["injected"], 0)
        self.assertEqual(audit["rejected_mass"], 1)

    def test_requires_exactly_one_sodium_in_formula(self):
        base = [candidate("CCO")]
        donors = [
            candidate("CC(=O)[O-].[Na+].[Na+]", formula="C2H3Na2O2"),
            candidate("CC(=O)[O-].[K+]", formula="C2H3KO2"),
        ]

        result, audit = inject_sodium_salts(
            base,
            donors,
            target_mass=monoisotopic_mass("C2H3Na2O2"),
            preserve_top=1,
            ppm=1_000.0,
        )

        self.assertEqual(result, base)
        self.assertEqual(audit["injected"], 0)
        self.assertEqual(audit["rejected_formula"], 2)

    def test_selects_only_the_two_closest_sodium_candidates(self):
        base = [candidate("CCO")]
        target = monoisotopic_mass("C2H5NaO")
        donors = [
            candidate(
                "[Na+].CC[O-]",
                formula="C2H5NaO",
                exact_mass=target + target * 2.5e-6,
            ),
            candidate(
                "[Na+].COC([O-])=O",
                formula="C2H3NaO3",
                exact_mass=target + target * 0.8e-6,
            ),
            candidate(
                "[Na+].CCOC([O-])=O",
                formula="C3H5NaO3",
                exact_mass=target + target * 1.8e-6,
            ),
        ]

        result, audit = inject_sodium_salts(
            base,
            donors,
            target_mass=target,
            preserve_top=1,
            max_candidates=2,
            ppm=3.0,
        )

        self.assertEqual(audit["eligible"], 3)
        self.assertEqual(audit["selected"], 2)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[1]["smiles"], "[Na+].COC([O-])=O")
        self.assertEqual(result[2]["smiles"], "[Na+].CCOC([O-])=O")

    def test_keeps_existing_tail_and_drops_only_from_the_end(self):
        base_smiles = ["C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC", "CCCCCCC"]
        base = [candidate(smiles) for smiles in base_smiles]
        sodium = candidate(
            "[Na+].CC[O-]",
            formula="C2H5NaO",
            exact_mass=monoisotopic_mass("C2H5NaO"),
        )

        result, audit = inject_sodium_salts(
            base,
            [sodium],
            target_mass=monoisotopic_mass("C2H5NaO"),
            preserve_top=3,
            max_candidates=1,
            ppm=3.0,
            limit=6,
        )

        self.assertEqual([item["smiles"] for item in result[:3]], base_smiles[:3])
        self.assertEqual(result[3]["smiles"], "[Na+].CC[O-]")
        self.assertEqual([item["smiles"] for item in result[4:]], ["CCCC", "CCCCC"])
        self.assertEqual(audit["dropped_base"], 2)

    def test_does_not_insert_a_duplicate_already_in_base_tail(self):
        base = [candidate("CCO"), candidate("[Na+].CC[O-]")]
        sodium = candidate(
            "[Na+].CC[O-]",
            formula="C2H5NaO",
            exact_mass=monoisotopic_mass("C2H5NaO"),
        )

        result, audit = inject_sodium_salts(
            base,
            [sodium],
            target_mass=monoisotopic_mass("C2H5NaO"),
            preserve_top=1,
            ppm=3.0,
        )

        self.assertEqual(result, base)
        self.assertEqual(audit["deduplicated"], 1)

    def test_returns_base_unchanged_when_pool_has_no_sodium(self):
        base = [candidate("CCO"), candidate("CCN")]

        result, audit = inject_sodium_salts(
            base,
            [],
            target_mass=monoisotopic_mass("C2H6O"),
            preserve_top=1,
        )

        self.assertEqual(result, base)
        self.assertEqual(audit["injected"], 0)


if __name__ == "__main__":
    unittest.main()
