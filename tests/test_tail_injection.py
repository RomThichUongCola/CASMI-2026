import unittest

from src.casmi.chem import monoisotopic_mass
from src.casmi.tail_injection import inject_tail_candidates, standardized_key14


class TailInjectionTest(unittest.TestCase):
    def test_preserves_frozen_prefix_and_ranks_donor_candidates(self):
        base = [
            {"key": "stale-1", "smiles": "CCO", "score": 0.9},
            {"key": "stale-2", "smiles": "CCN", "score": 0.8},
            {"key": "stale-3", "smiles": "CCCl", "score": 0.7},
            {"key": "stale-4", "smiles": "CCBr", "score": 0.6},
        ]
        donor = [
            {"key": "stale-5", "smiles": "CCC", "score": 0.5},
            {"key": "stale-6", "smiles": "CCF", "score": 0.4},
        ]

        result, audit = inject_tail_candidates(
            base,
            [donor],
            target_mass=None,
            preserve_top=2,
            tail_size=2,
            donor_weight=1.0,
        )

        self.assertEqual([item["smiles"] for item in result[:2]], ["CCO", "CCN"])
        self.assertEqual([item["smiles"] for item in result[2:]], ["CCC", "CCF"])
        self.assertEqual(audit["frozen"], 2)
        self.assertEqual(audit["injected"], 2)
        self.assertEqual(result[0]["key"], standardized_key14("CCO"))
        self.assertEqual(result[1]["key"], standardized_key14("CCN"))

    def test_rejects_donor_outside_mass_shell(self):
        base = [{"key": "stale", "smiles": "CCO", "score": 0.9}]
        donor = [{"key": "wrong", "smiles": "CCC", "score": 99.0}]

        result, audit = inject_tail_candidates(
            base,
            [donor],
            target_mass=monoisotopic_mass("C2H6O"),
            preserve_top=1,
            tail_size=1,
        )

        self.assertEqual([item["smiles"] for item in result], ["CCO"])
        self.assertEqual(audit["injected"], 0)
        self.assertEqual(audit["rejected_mass"], 1)

    def test_deduplicates_tautomer_equivalent_donor_candidates(self):
        base = [{"key": "stale", "smiles": "CCO", "score": 0.9}]
        donor = [
            {"key": "raw-keto", "smiles": "CC(=O)C", "score": 0.5},
            {"key": "raw-enol", "smiles": "CC(O)=C", "score": 0.4},
        ]

        result, audit = inject_tail_candidates(
            base,
            [donor],
            target_mass=None,
            preserve_top=1,
            tail_size=2,
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(audit["deduplicated"], 1)
        self.assertEqual(result[1]["key"], standardized_key14("CC(=O)C"))

    def test_rejects_duplicate_identity_in_frozen_prefix(self):
        base = [
            {"key": "one", "smiles": "CCO", "score": 0.9},
            {"key": "two", "smiles": "CCO", "score": 0.8},
        ]

        with self.assertRaisesRegex(ValueError, "duplicate"):
            inject_tail_candidates(
                base,
                [],
                target_mass=None,
                preserve_top=2,
                tail_size=1,
            )

    def test_keeps_the_stronger_base_tail_candidate(self):
        base = [
            {"key": "head", "smiles": "CCO", "score": 0.9},
            {"key": "tail", "smiles": "CCN", "score": 0.8},
        ]
        donor = [{"key": "weak", "smiles": "CCC", "score": 0.1}]

        result, _ = inject_tail_candidates(
            base,
            [donor],
            target_mass=None,
            preserve_top=1,
            tail_size=1,
            donor_weight=0.1,
        )

        self.assertEqual([item["smiles"] for item in result], ["CCO", "CCN"])


if __name__ == "__main__":
    unittest.main()
