from collections import Counter
import unittest

import pandas as pd

from src.casmi.fragment_edit import (
    FragmentCandidate,
    FragmentSplit,
    FragmentSubstituent,
    FragmentVocabulary,
    attachment_context,
    build_fragment_vocabulary,
    count_fragment_substituents,
    derive_fragment_candidates,
    merge_fragment_counts,
    single_cut_splits,
)
from src.casmi.chem import monoisotopic_mass
from scripts.mine_fragment_vocabulary import (
    merge_coverages,
    select_gallery_smiles,
)


class FragmentSplitTest(unittest.TestCase):
    def test_anisole_produces_ether_attachment_split(self):
        splits = single_cut_splits("COc1ccccc1")

        self.assertIn(
            FragmentSplit(
                core="c1ccc(O[*:1])cc1",
                substituent="C[*:1]",
                context="O|0|1.0|2|0",
                core_heavy_atoms=7,
                substituent_heavy_atoms=1,
            ),
            splits,
        )

    def test_attachment_context_distinguishes_aromatic_and_aliphatic_n(self):
        aromatic = attachment_context("c1cc[n+]([*:1])cc1")
        aliphatic = attachment_context("C1CCN([*:1])CC1")

        self.assertEqual(aromatic, "N|1|1.0|3|1")
        self.assertEqual(aliphatic, "N|0|1.0|3|0")
        self.assertNotEqual(aromatic, aliphatic)

    def test_attachment_context_includes_neighbor_degree(self):
        degree_two = attachment_context("CO[*:1]")
        degree_three = attachment_context("C[O+](C)[*:1]")

        self.assertEqual(degree_two, "O|0|1.0|2|0")
        self.assertEqual(degree_three, "O|0|1.0|3|1")
        self.assertNotEqual(degree_two, degree_three)

    def test_invalid_parent_returns_no_splits(self):
        self.assertEqual(single_cut_splits("not-a-smiles"), [])


class FragmentVocabularyTest(unittest.TestCase):
    def test_builds_context_vocabulary_with_support_and_stable_order(self):
        molecules = [
            "COc1ccccc1",
            "CCOc1ccccc1",
            "COc1ccc(C)cc1",
            "CCOc1ccc(C)cc1",
        ]
        counts = count_fragment_substituents(molecules)

        vocabulary = build_fragment_vocabulary(
            counts,
            min_support=2,
            top_k_per_context=10,
            metadata={"source": "unit-test"},
        )

        context = "O|0|1.0|2|0"
        self.assertEqual(
            vocabulary.contexts[context],
            (
                FragmentSubstituent("CC[*:1]", 2),
                FragmentSubstituent("C[*:1]", 2),
            ),
        )
        self.assertTrue(
            all(
                substituent.support >= 2
                for entries in vocabulary.contexts.values()
                for substituent in entries
            )
        )
        self.assertEqual(vocabulary.metadata["source"], "unit-test")

    def test_vocabulary_json_round_trip_preserves_entries(self):
        vocabulary = FragmentVocabulary(
            contexts={
                "O|0|1.0|2|0": (
                    FragmentSubstituent("C[*:1]", 8),
                    FragmentSubstituent("CC[*:1]", 5),
                )
            },
            metadata={"min_support": 5},
        )

        restored = FragmentVocabulary.from_dict(vocabulary.to_dict())

        self.assertEqual(restored, vocabulary)

    def test_merge_fragment_counts_adds_worker_partials(self):
        merged = merge_fragment_counts(
            [
                {"O|0|1.0|2|0": Counter({"C[*:1]": 2})},
                {"O|0|1.0|2|0": Counter({"C[*:1]": 3, "CC[*:1]": 1})},
            ]
        )

        self.assertEqual(
            merged["O|0|1.0|2|0"],
            Counter({"C[*:1]": 5, "CC[*:1]": 1}),
        )

    def test_gallery_selection_excludes_query_even_if_present(self):
        frame = pd.DataFrame(
            {
                "key14": ["G1", "Q1", "G2"],
                "smiles": ["COC", "CCOC", "CCN"],
            }
        )
        coverage = {
            "gallery_keys": ["G1", "G2"],
            "query_keys": ["Q1"],
        }

        self.assertEqual(
            select_gallery_smiles(frame, coverage),
            ["COC", "CCN"],
        )
        self.assertEqual(
            select_gallery_smiles(frame, coverage, gallery_limit=1),
            ["COC"],
        )

    def test_gallery_selection_supports_key_column_and_deduplicates(self):
        frame = pd.DataFrame(
            {
                "key": ["G1", "G1", "Q1", "G2"],
                "smiles": ["COC", "COC", "CCOC", "CCN"],
            }
        )
        coverage = {
            "gallery_keys": ["G1", "G2"],
            "query_keys": ["Q1"],
        }

        selected = select_gallery_smiles(
            frame,
            coverage,
            key_column="key",
        )

        self.assertEqual(selected, ["COC", "CCN"])

    def test_gallery_selection_reads_query_keys_from_coverage_rows(self):
        frame = pd.DataFrame(
            {
                "key14": ["G1", "Q1"],
                "smiles": ["COC", "CCOC"],
            }
        )
        coverage = {
            "gallery_keys": ["G1", "Q1"],
            "rows": [{"key": "Q1"}],
        }

        with self.assertRaisesRegex(AssertionError, "overlap"):
            select_gallery_smiles(frame, coverage)

    def test_merge_coverages_unions_gallery_and_excludes_all_queries(self):
        merged = merge_coverages(
            [
                {
                    "gallery_keys": ["G1", "Q2"],
                    "query_keys": ["Q1"],
                },
                {
                    "gallery_keys": ["G2", "Q1"],
                    "query_keys": ["Q2"],
                },
            ]
        )

        self.assertEqual(merged["gallery_keys"], ["G1", "G2"])
        self.assertEqual(merged["query_keys"], ["Q1", "Q2"])
        self.assertEqual(merged["coverage_count"], 2)


class FragmentReplacementTest(unittest.TestCase):
    def setUp(self):
        self.vocabulary = FragmentVocabulary(
            contexts={
                "O|0|1.0|2|0": (
                    FragmentSubstituent("C[*:1]", 10),
                    FragmentSubstituent("CC[*:1]", 7),
                    FragmentSubstituent("CCC[*:1]", 3),
                )
            },
            metadata={},
        )

    def test_replaces_methyl_with_ethyl_on_ether_attachment(self):
        candidates = derive_fragment_candidates(
            "COc1ccccc1",
            monoisotopic_mass("C8H10O"),
            self.vocabulary,
            tol_da=0.004,
            target_formula="C8H10O",
        )

        self.assertIn("CCOc1ccccc1", {item.smiles for item in candidates})
        ethoxy = next(
            item for item in candidates if item.smiles == "CCOc1ccccc1"
        )
        self.assertEqual(ethoxy.support, 7)
        self.assertEqual(ethoxy.from_substituent, "C[*:1]")
        self.assertEqual(ethoxy.to_substituent, "CC[*:1]")
        self.assertEqual(ethoxy.steps, 1)

    def test_replacement_never_returns_the_unchanged_parent(self):
        candidates = derive_fragment_candidates(
            "COc1ccccc1",
            monoisotopic_mass("C7H8O"),
            self.vocabulary,
            tol_da=0.004,
            target_formula="C7H8O",
        )

        self.assertNotIn("COc1ccccc1", {item.smiles for item in candidates})

    def test_exact_formula_filter_rejects_replacement(self):
        candidates = derive_fragment_candidates(
            "COc1ccccc1",
            monoisotopic_mass("C8H10O"),
            self.vocabulary,
            tol_da=0.004,
            target_formula="C9H12O",
        )

        self.assertEqual(candidates, [])

    def test_invalid_parent_returns_no_replacements(self):
        self.assertEqual(
            derive_fragment_candidates(
                "not-a-smiles",
                100.0,
                self.vocabulary,
                tol_da=0.004,
            ),
            [],
        )

    def test_candidates_are_unique_support_ordered_and_capped(self):
        candidates = derive_fragment_candidates(
            "COc1ccccc1",
            monoisotopic_mass("C8H10O"),
            self.vocabulary,
            tol_da=200.0,
            max_candidates=2,
        )

        self.assertEqual(len(candidates), 2)
        self.assertEqual(len({item.smiles for item in candidates}), 2)
        self.assertEqual(candidates[0].support, 7)
        self.assertEqual(candidates[1].support, 3)
        self.assertIsInstance(candidates[0], FragmentCandidate)


if __name__ == "__main__":
    unittest.main()
