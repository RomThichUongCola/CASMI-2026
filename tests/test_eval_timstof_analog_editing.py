import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.casmi.chem import monoisotopic_mass
from src.casmi.fragment_edit import FragmentSubstituent, FragmentVocabulary
from scripts.eval_timstof_analog_editing import (
    _apply_support_boost,
    _candidate_score,
    _key14,
    build_external_query_table,
    evaluate_external_queries,
    evaluate_query_analog_editing,
    summarize_analog_editing,
)


class AnalogEditingEvaluatorTest(unittest.TestCase):
    def test_support_boost_is_normalized_within_the_query(self):
        generated = {
            "manual": {"score": 0.8, "method": "manual", "support": 0},
            "strong": {"score": 0.7, "method": "fragment", "support": 10},
            "weak": {"score": 0.6, "method": "fragment", "support": 2},
        }

        _apply_support_boost(generated, 0.05)

        self.assertAlmostEqual(generated["manual"]["score"], 0.8)
        self.assertAlmostEqual(generated["strong"]["score"], 0.75)
        self.assertAlmostEqual(generated["weak"]["score"], 0.61)
        self.assertAlmostEqual(generated["strong"]["support_ratio"], 1.0)
        self.assertAlmostEqual(generated["weak"]["support_ratio"], 0.2)

    def test_support_boost_rejects_negative_values(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _apply_support_boost({}, -0.1)

    def test_candidate_score_can_incorporate_predicted_query_fingerprint(self):
        parent_only = _candidate_score(1.0, 0.0, steps=1)
        blended = _candidate_score(
            1.0,
            0.0,
            steps=1,
            query_tanimoto=1.0,
            fingerprint_weight=0.25,
        )

        self.assertAlmostEqual(parent_only, 0.4)
        self.assertAlmostEqual(blended, 0.55)

    def test_key14_standardizes_tautomers(self):
        keto = _key14("CC(=O)C")
        enol = _key14("CC(O)=C")

        self.assertIsNotNone(keto)
        self.assertEqual(keto, enol)

    def test_key14_falls_back_when_tautomer_binding_is_incompatible(self):
        class BrokenEnumerator:
            def Canonicalize(self, _molecule):
                raise TypeError("incompatible RDKit binding")

        with patch(
            "scripts.eval_timstof_analog_editing._tautomer_enumerator",
            return_value=BrokenEnumerator(),
        ):
            key = _key14("CC")

        self.assertIsNotNone(key)
        self.assertEqual(len(key), 14)

    def test_query_ranks_candidate_with_different_raw_tautomer_key(self):
        gallery = pd.DataFrame(
            [
                {
                    "key": "PARENT",
                    "smiles": "CCc1ccccc1",
                    "formula": "C8H10",
                    "neutral_mass": monoisotopic_mass("C8H10"),
                    "embedding": np.asarray([1.0, 0.0], dtype=np.float32),
                }
            ]
        )
        query = pd.Series(
            {
                "key": "VEIIEWOTAHXGKS",
                "smiles": "C=C(O)c1ccccc1",
                "formula": "C8H8O",
                "neutral_mass": monoisotopic_mass("C8H8O"),
                "embedding": np.asarray([1.0, 0.0], dtype=np.float32),
            }
        )

        result = evaluate_query_analog_editing(
            query,
            gallery,
            parents=1,
            max_steps=2,
            max_per_parent=100,
            ppm=10.0,
            target_formula=None,
        )

        self.assertTrue(result["target_generated"])
        self.assertEqual(result["generated_rank"], 1)

    def test_query_generates_exact_target_from_top_analog(self):
        gallery = pd.DataFrame(
            [
                {
                    "key": "PARENT",
                    "smiles": "c1ccccc1",
                    "formula": "C6H6",
                    "neutral_mass": monoisotopic_mass("C6H6"),
                    "embedding": np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
                },
                {
                    "key": "OTHER1",
                    "smiles": "C1CCCCC1",
                    "formula": "C6H12",
                    "neutral_mass": monoisotopic_mass("C6H12"),
                    "embedding": np.asarray([0.7, 0.7, 0.0], dtype=np.float32),
                },
                {
                    "key": "OTHER2",
                    "smiles": "CCCCCC",
                    "formula": "C6H14",
                    "neutral_mass": monoisotopic_mass("C6H14"),
                    "embedding": np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
                },
            ]
        )
        target_key = _key14("Oc1ccccc1")
        query = pd.Series(
            {
                "key": target_key,
                "smiles": "Oc1ccccc1",
                "formula": "C6H6O",
                "neutral_mass": monoisotopic_mass("C6H6O"),
                "embedding": np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
            }
        )

        result = evaluate_query_analog_editing(
            query,
            gallery,
            parents=3,
            max_steps=1,
            max_per_parent=60,
            ppm=10.0,
            target_formula=None,
        )

        self.assertEqual(result["generated_exact_hits"], 1)
        self.assertEqual(result["mixed_exact_hits"], 1)
        self.assertTrue(result["target_generated"])
        self.assertNotIn(target_key, result["parent_keys"])
        self.assertEqual(result["generated_rank"], 1)
        self.assertEqual(result["n_manual_generated"], 1)
        self.assertEqual(result["n_fragment_generated"], 0)

    def test_query_uses_fragment_vocabulary_to_generate_heldout_target(self):
        gallery = pd.DataFrame(
            [
                {
                    "key": "PARENT",
                    "smiles": "COc1ccccc1",
                    "formula": "C7H8O",
                    "neutral_mass": monoisotopic_mass("C7H8O"),
                    "embedding": np.asarray([1.0, 0.0], dtype=np.float32),
                },
                {
                    "key": "OTHER",
                    "smiles": "C1CCCCC1",
                    "formula": "C6H12",
                    "neutral_mass": monoisotopic_mass("C6H12"),
                    "embedding": np.asarray([0.0, 1.0], dtype=np.float32),
                },
            ]
        )
        target_key = _key14("CCOc1ccccc1")
        query = pd.Series(
            {
                "key": target_key,
                "smiles": "CCOc1ccccc1",
                "formula": "C8H10O",
                "neutral_mass": monoisotopic_mass("C8H10O"),
                "embedding": np.asarray([1.0, 0.0], dtype=np.float32),
            }
        )
        vocabulary = FragmentVocabulary(
            contexts={
                "O|0|1.0|2|0": (
                    FragmentSubstituent("C[*:1]", 10),
                    FragmentSubstituent("CC[*:1]", 7),
                )
            },
            metadata={},
        )

        result = evaluate_query_analog_editing(
            query,
            gallery,
            parents=2,
            max_steps=1,
            max_per_parent=60,
            ppm=10.0,
            target_formula=None,
            fragment_vocabulary=vocabulary,
        )

        self.assertTrue(result["target_generated"])
        self.assertGreaterEqual(result["n_fragment_generated"], 1)
        self.assertEqual(result["generated_top25"][0]["method"], "fragment")

    def test_generated_only_skips_gallery_mixing(self):
        gallery = pd.DataFrame(
            [
                {
                    "key": "PARENT",
                    "smiles": "COc1ccccc1",
                    "formula": "C7H8O",
                    "neutral_mass": monoisotopic_mass("C7H8O"),
                    "embedding": np.asarray([1.0, 0.0], dtype=np.float32),
                },
                {
                    "key": "DISTRACTOR",
                    "smiles": "CCCCCCC",
                    "formula": "C7H16",
                    "neutral_mass": monoisotopic_mass("C7H16"),
                    "embedding": np.asarray([0.0, 1.0], dtype=np.float32),
                },
            ]
        )
        target_key = _key14("CCOc1ccccc1")
        query = pd.Series(
            {
                "key": target_key,
                "smiles": "CCOc1ccccc1",
                "formula": "C8H10O",
                "neutral_mass": monoisotopic_mass("C8H10O"),
                "embedding": np.asarray([1.0, 0.0], dtype=np.float32),
            }
        )
        vocabulary = FragmentVocabulary(
            contexts={
                "O|0|1.0|2|0": (
                    FragmentSubstituent("C[*:1]", 10),
                    FragmentSubstituent("CC[*:1]", 7),
                )
            },
            metadata={},
        )

        result = evaluate_query_analog_editing(
            query,
            gallery,
            parents=1,
            max_steps=1,
            max_per_parent=60,
            ppm=10.0,
            target_formula=None,
            fragment_vocabulary=vocabulary,
            include_gallery_candidates=False,
        )

        self.assertEqual(result["n_mixed"], result["n_generated"])
        self.assertEqual(
            [row["key"] for row in result["mixed_top25"]],
            [row["key"] for row in result["generated_top25"]],
        )

    def test_summary_uses_recall_and_mrr_at_25(self):
        rows = [
            {
                "key": "A",
                "parent_keys": ["X"],
                "target_generated": True,
                "generated_rank": 1,
                "mixed_rank": 3,
                "n_generated": 10,
                "n_mixed": 20,
                "min_generated_mass_error_ppm": 0.1,
                "max_parent_tanimoto": 0.8,
            },
            {
                "key": "B",
                "parent_keys": ["Y"],
                "target_generated": True,
                "generated_rank": 26,
                "mixed_rank": 30,
                "n_generated": 30,
                "n_mixed": 40,
                "min_generated_mass_error_ppm": 0.3,
                "max_parent_tanimoto": 0.5,
            },
            {
                "key": "C",
                "parent_keys": ["Z"],
                "target_generated": False,
                "generated_rank": None,
                "mixed_rank": None,
                "n_generated": 5,
                "n_mixed": 15,
                "min_generated_mass_error_ppm": None,
                "max_parent_tanimoto": 0.2,
            },
        ]

        summary = summarize_analog_editing(rows)

        self.assertAlmostEqual(summary["generated_exact_rate"], 2 / 3)
        self.assertAlmostEqual(summary["generated_recall25"], 1 / 3)
        self.assertAlmostEqual(summary["generated_mrr"], 1 / 3)
        self.assertAlmostEqual(summary["mixed_recall25"], 1 / 3)
        self.assertAlmostEqual(summary["mixed_mrr"], 1 / 9)
        self.assertEqual(summary["n_queries"], 3)

    def test_external_query_table_normalizes_key_and_formula(self):
        frame = pd.DataFrame(
            [
                {
                    "key14": "Q1",
                    "smiles": "CCO",
                    "neutral_mass": monoisotopic_mass("C2H6O"),
                }
            ]
        )
        embeddings = np.asarray([[3.0, 4.0]], dtype=np.float32)

        table = build_external_query_table(
            frame,
            embeddings,
            key_column="key14",
        )

        self.assertEqual(table.loc[0, "key"], "Q1")
        self.assertEqual(table.loc[0, "smiles"], "CCO")
        self.assertEqual(table.loc[0, "formula"], "C2H6O")
        self.assertAlmostEqual(
            table.loc[0, "neutral_mass"],
            monoisotopic_mass("C2H6O"),
        )
        np.testing.assert_allclose(table.loc[0, "embedding"], [3.0, 4.0])

    def test_external_evaluation_rejects_query_key_in_gallery(self):
        frame = pd.DataFrame(
            [
                {
                    "key": "Q1",
                    "smiles": "CCO",
                    "neutral_mass": monoisotopic_mass("C2H6O"),
                    "instrument": "timsTOF",
                }
            ]
        )
        query = pd.DataFrame(
            [
                {
                    "key14": "Q1",
                    "smiles": "CCO",
                    "neutral_mass": monoisotopic_mass("C2H6O"),
                }
            ]
        )
        embeddings = np.asarray([[1.0, 0.0]], dtype=np.float32)

        with self.assertRaisesRegex(AssertionError, "overlap"):
            evaluate_external_queries(
                frame,
                embeddings,
                query,
                embeddings,
                key_column="key14",
            )

    def test_external_overlap_check_runs_before_mass_filtering(self):
        frame = pd.DataFrame(
            [
                {
                    "key": "Q1",
                    "smiles": "CCO",
                    "neutral_mass": monoisotopic_mass("C2H6O"),
                    "instrument": "timsTOF",
                }
            ]
        )
        query = pd.DataFrame(
            [
                {
                    "key14": "Q1",
                    "smiles": "CCO",
                    "neutral_mass": -1.0,
                },
                {
                    "key14": "Q2",
                    "smiles": "CCN",
                    "neutral_mass": monoisotopic_mass("C2H7N"),
                },
            ]
        )
        frame_embeddings = np.asarray([[1.0, 0.0]], dtype=np.float32)
        query_embeddings = np.asarray(
            [[1.0, 0.0], [1.0, 0.0]],
            dtype=np.float32,
        )

        with self.assertRaisesRegex(AssertionError, "overlap"):
            evaluate_external_queries(
                frame,
                frame_embeddings,
                query,
                query_embeddings,
                key_column="key14",
            )

    def test_external_evaluation_uses_fragment_vocabulary(self):
        frame = pd.DataFrame(
            [
                {
                    "key": "PARENT",
                    "smiles": "COc1ccccc1",
                    "neutral_mass": monoisotopic_mass("C7H8O"),
                    "instrument": "timsTOF",
                },
                {
                    "key": "OTHER",
                    "smiles": "C1CCCCC1",
                    "neutral_mass": monoisotopic_mass("C6H12"),
                    "instrument": "timsTOF",
                },
            ]
        )
        query = pd.DataFrame(
            [
                {
                    "key14": _key14("CCOc1ccccc1"),
                    "smiles": "CCOc1ccccc1",
                    "neutral_mass": monoisotopic_mass("C8H10O"),
                }
            ]
        )
        embeddings = np.asarray(
            [[1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        )
        vocabulary = FragmentVocabulary(
            contexts={
                "O|0|1.0|2|0": (
                    FragmentSubstituent("C[*:1]", 10),
                    FragmentSubstituent("CC[*:1]", 7),
                )
            },
            metadata={},
        )

        result = evaluate_external_queries(
            frame,
            embeddings,
            query,
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            key_column="key14",
            fragment_vocabulary=vocabulary,
        )

        self.assertEqual(result["evaluation_mode"], "external_query")
        self.assertTrue(result["rows"][0]["target_generated"])
        self.assertGreaterEqual(result["rows"][0]["n_fragment_generated"], 1)

    def test_external_spectral_rerank_selects_useful_parent(self):
        frame = pd.DataFrame(
            [
                {
                    "key": "POOR",
                    "smiles": "C1CCCCC1",
                    "neutral_mass": monoisotopic_mass("C6H12"),
                    "instrument": "timsTOF",
                    "mz": np.asarray([300.0], dtype=np.float32),
                    "intensity": np.asarray([1.0], dtype=np.float32),
                },
                {
                    "key": "GOOD",
                    "smiles": "COc1ccccc1",
                    "neutral_mass": monoisotopic_mass("C7H8O"),
                    "instrument": "timsTOF",
                    "mz": np.asarray([100.0, 200.0], dtype=np.float32),
                    "intensity": np.asarray([1.0, 1.0], dtype=np.float32),
                },
            ]
        )
        query = pd.DataFrame(
            [
                {
                    "key14": _key14("CCOc1ccccc1"),
                    "smiles": "CCOc1ccccc1",
                    "neutral_mass": monoisotopic_mass("C8H10O"),
                    "ms2_mzs": np.asarray([100.0, 200.0], dtype=np.float32),
                    "ms2_it": np.asarray([1.0, 1.0], dtype=np.float32),
                }
            ]
        )
        vocabulary = FragmentVocabulary(
            contexts={
                "O|0|1.0|2|0": (
                    FragmentSubstituent("C[*:1]", 10),
                    FragmentSubstituent("CC[*:1]", 7),
                )
            },
            metadata={},
        )

        result = evaluate_external_queries(
            frame,
            np.asarray([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32),
            query,
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            key_column="key14",
            parents=1,
            max_steps=1,
            max_per_parent=60,
            fragment_vocabulary=vocabulary,
            parent_rerank_spectra=True,
            spectral_weight=0.5,
        )

        row = result["rows"][0]
        self.assertEqual(row["parent_keys"], ["GOOD"])
        self.assertTrue(row["target_generated"])
        self.assertTrue(result["config"]["parent_rerank_spectra"])
        self.assertEqual(result["config"]["parent_pool"], 256)


if __name__ == "__main__":
    unittest.main()
