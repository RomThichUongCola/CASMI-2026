import time
import unittest

import numpy as np
import pandas as pd

from scripts.eval_gen_candidate_coverage import (
    build_molecule_table,
    coverage_summary,
    evaluate_candidate_coverage,
    mean_normalized_embeddings,
    ppm_within,
    split_molecules_by_key,
)


class EmbeddingTest(unittest.TestCase):
    def test_mean_normalized_embeddings_averages_each_molecule(self):
        values = np.asarray(
            [[100.0, 0.0], [0.0, 2.0], [-3.0, 4.0]],
            dtype=np.float32,
        )
        means, counts = mean_normalized_embeddings(
            values,
            np.asarray([0, 0, 1], dtype=np.int64),
        )

        self.assertEqual(means.shape, (2, 2))
        np.testing.assert_allclose(
            means[0],
            np.asarray([2**-0.5, 2**-0.5], dtype=np.float32),
            atol=1e-6,
        )
        np.testing.assert_allclose(means[1], [-0.6, 0.8], atol=1e-6)
        np.testing.assert_array_equal(counts, [2, 1])

    def test_mean_normalized_embeddings_rejects_zero_group(self):
        with self.assertRaisesRegex(ValueError, "zero"):
            mean_normalized_embeddings(
                np.zeros((1, 4), dtype=np.float32),
                np.asarray([0], dtype=np.int64),
            )

    def test_mean_normalized_embeddings_rejects_zero_group_mean(self):
        with self.assertRaisesRegex(ValueError, "zero"):
            mean_normalized_embeddings(
                np.asarray([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32),
                np.asarray([0, 0], dtype=np.int64),
            )


class MassWindowTest(unittest.TestCase):
    def test_ppm_window_is_relative_to_target_mass(self):
        mask = ppm_within(
            100.0,
            np.asarray([99.998, 99.999, 100.0, 100.001, 100.002]),
            ppm=10.0,
        )
        np.testing.assert_array_equal(mask, [False, True, True, True, False])


class MoleculeTableTest(unittest.TestCase):
    def test_build_molecule_table_scales_to_many_unique_keys(self):
        count = 4000
        frame = pd.DataFrame(
            {
                "key": [f"K{i}" for i in range(count)],
                "smiles": ["CCO"] * count,
                "neutral_mass": np.arange(count, dtype=np.float64) + 1.0,
                "instrument": ["timsTOF"] * count,
            }
        )
        embeddings = np.ones((count, 2), dtype=np.float32)

        started = time.perf_counter()
        table = build_molecule_table(frame, embeddings, instrument="timsTOF")
        elapsed = time.perf_counter() - started

        self.assertEqual(len(table), count)
        self.assertLess(elapsed, 3.0)

    def test_build_molecule_table_groups_timstof_spectra_by_key(self):
        frame = pd.DataFrame(
            [
                {
                    "key": "A",
                    "smiles": "CCO",
                    "neutral_mass": 40.0,
                    "instrument": "timsTOF",
                },
                {
                    "key": "B",
                    "smiles": "CCC",
                    "neutral_mass": 44.0,
                    "instrument": "timsTOF",
                },
                {
                    "key": "A",
                    "smiles": "CCO",
                    "neutral_mass": 42.0,
                    "instrument": "timsTOF",
                },
                {
                    "key": "C",
                    "smiles": "CCN",
                    "neutral_mass": 45.0,
                    "instrument": "Orbitrap",
                },
            ]
        )
        embeddings = np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 2.0], [1.0, 1.0]],
            dtype=np.float32,
        )

        table = build_molecule_table(frame, embeddings, instrument="timsTOF")

        self.assertEqual(table.key.tolist(), ["A", "B"])
        self.assertEqual(table.n_spectra.tolist(), [2, 1])
        self.assertEqual(table.smiles.tolist(), ["CCO", "CCC"])
        self.assertEqual(table.neutral_mass.tolist(), [41.0, 44.0])
        np.testing.assert_allclose(table.loc[0, "embedding"], [1 / 2**0.5, 1 / 2**0.5])
        np.testing.assert_allclose(table.loc[1, "embedding"], [0.0, 1.0])

    def test_build_molecule_table_can_use_all_instruments(self):
        frame = pd.DataFrame(
            [
                {
                    "key": "A",
                    "smiles": "CCO",
                    "neutral_mass": 46.0,
                    "instrument": "timsTOF",
                },
                {
                    "key": "B",
                    "smiles": "CCC",
                    "neutral_mass": 44.0,
                    "instrument": "Orbitrap",
                },
            ]
        )
        embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

        table = build_molecule_table(frame, embeddings, instrument=None)

        self.assertEqual(table.key.tolist(), ["A", "B"])


class CoverageSummaryTest(unittest.TestCase):
    def test_summary_counts_formula_mass_and_structural_coverage(self):
        summary = coverage_summary(
            [
                {
                    "n_formula": 0,
                    "n_mass": 0,
                    "max_analog_tanimoto": 0.2,
                },
                {
                    "n_formula": 2,
                    "n_mass": 3,
                    "max_analog_tanimoto": 0.6,
                },
                {
                    "n_formula": 4,
                    "n_mass": 9,
                    "max_analog_tanimoto": 0.8,
                },
            ]
        )

        self.assertEqual(summary["n_queries"], 3)
        self.assertEqual(summary["formula_covered"], 2)
        self.assertEqual(summary["mass_covered"], 2)
        self.assertEqual(summary["analog_ge_0_5"], 2)
        self.assertEqual(summary["analog_ge_0_7"], 1)
        self.assertAlmostEqual(summary["median_n_formula"], 2.0)
        self.assertAlmostEqual(summary["median_n_mass"], 3.0)
        self.assertAlmostEqual(summary["median_max_analog_tanimoto"], 0.6)


class CandidateCoverageTest(unittest.TestCase):
    def test_split_molecules_by_key_preserves_rows_without_overlap(self):
        molecules = pd.DataFrame(
            {
                "key": [f"K{i}" for i in range(20)],
                "smiles": ["CC"] * 20,
                "neutral_mass": [46.0] * 20,
            }
        )

        gallery, queries = split_molecules_by_key(
            molecules,
            val_fraction=0.3,
            seed=4,
        )

        self.assertFalse(set(gallery["key"]) & set(queries["key"]))
        self.assertEqual(
            sorted(pd.concat([gallery, queries])["key"].tolist()),
            sorted(molecules["key"].tolist()),
        )
        self.assertEqual(len(gallery) + len(queries), len(molecules))

    def test_evaluation_keeps_query_and_gallery_keys_disjoint(self):
        frame = pd.DataFrame(
            [
                {
                    "key": f"K{i}",
                    "smiles": smiles,
                    "neutral_mass": mass,
                    "instrument": "timsTOF",
                }
                for i, (smiles, mass) in enumerate(
                    [
                        ("CCO", 46.0),
                        ("CCC", 44.0),
                        ("CCN", 45.0),
                        ("c1ccccc1", 78.0),
                        ("CC(=O)O", 60.0),
                        ("CCCl", 64.0),
                    ]
                )
            ]
        )
        embeddings = np.eye(6, dtype=np.float32)

        result = evaluate_candidate_coverage(
            frame,
            embeddings,
            val_fraction=0.34,
            max_queries=1,
            k=2,
        )

        self.assertEqual(result["summary"]["n_queries"], 1)
        self.assertEqual(result["exact_hits"], 0)
        self.assertNotIn(result["rows"][0]["key"], result["gallery_keys"])
        self.assertIn("n_formula", result["rows"][0])
        self.assertIn("n_mass", result["rows"][0])
        self.assertIn("max_analog_tanimoto", result["rows"][0])


if __name__ == "__main__":
    unittest.main()
