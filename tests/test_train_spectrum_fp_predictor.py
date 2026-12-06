from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch

from scripts.train_spectrum_fp_predictor import (
    SpectrumFingerprintModel,
    _load_frame,
    build_peak_block,
    fingerprint_loss,
    holdout_keys_from_queries,
    select_embedding_rows,
    split_training_frame,
)


class SpectrumFingerprintTrainingTest(unittest.TestCase):
    def test_build_peak_block_pads_and_normalizes_by_precursor(self):
        frame = pd.DataFrame(
            {
                "mz": [[20.0, 80.0], [30.0]],
                "intensity": [[1.0, 2.0], [4.0]],
                "precursor_mz": [100.0, 120.0],
            }
        )

        peaks, mask = build_peak_block(frame, max_peaks=4)

        self.assertEqual(tuple(peaks.shape), (2, 3, 4))
        self.assertEqual(tuple(mask.shape), (2, 4))
        self.assertEqual(mask[0].tolist(), [True, True, False, False])
        self.assertFalse(bool(mask[0, 2:].any()))
        self.assertAlmostEqual(float(peaks[0, 0, 0]), 0.2, places=6)
        self.assertAlmostEqual(float(peaks[0, 0, 1]), 0.8, places=6)
        self.assertAlmostEqual(float(peaks[0, 1, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(peaks[0, 1, 1]), 1.0, places=6)
        self.assertTrue(np.allclose(peaks[0, :, 2:], 0.0))

    def test_split_training_frame_excludes_holdout_and_keeps_keys_disjoint(self):
        frame = pd.DataFrame(
            {
                "key": ["a", "a", "b", "b", "c", "c", "d", "d"],
                "smiles": ["C"] * 8,
            }
        )

        train, validation = split_training_frame(
            frame,
            holdout_keys={"c"},
            seed=7,
            val_fraction=0.34,
        )

        self.assertFalse({"c"} & set(train["key"]))
        self.assertFalse({"c"} & set(validation["key"]))
        self.assertFalse(set(train["key"]) & set(validation["key"]))

    def test_model_returns_finite_fingerprint_logits(self):
        model = SpectrumFingerprintModel(
            embedding_dim=8,
            fp_bits=2048,
            hidden_dim=64,
        )
        peaks = torch.randn(2, 3, 16)
        mask = torch.ones(2, 16, dtype=torch.bool)
        metadata = torch.randn(2, 6)
        embeddings = torch.randn(2, 8)

        with torch.no_grad():
            logits = model(peaks, mask, metadata, embeddings)

        self.assertEqual(tuple(logits.shape), (2, 2048))
        self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_load_frame_reads_the_parquet_schema(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.parquet"
            pd.DataFrame(
                {
                    "key": ["a"],
                    "smiles": ["C"],
                    "precursor_mz": [32.0],
                    "neutral_mass": [31.0],
                    "adduct": ["[M+H]+"],
                    "collision_energy_ev": [20.0],
                    "instrument": ["timsTOF"],
                    "mz": [[30.0]],
                    "intensity": [[1.0]],
                }
            ).to_parquet(path, index=False)

            loaded = _load_frame(
                path,
                instrument="timsTOF",
                max_rows=0,
                seed=0,
            )

            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded.loc[0, "key"], "a")
            self.assertEqual(loaded.loc[0, "_source_index"], 0)

    def test_embedding_rows_follow_source_indices_after_sampling(self):
        embeddings = np.arange(20, dtype=np.float32).reshape(10, 2)
        frame = pd.DataFrame({"_source_index": [3, 1, 4]})

        selected = select_embedding_rows(embeddings, frame)

        self.assertTrue(
            np.array_equal(
                selected,
                np.asarray([[6.0, 7.0], [2.0, 3.0], [8.0, 9.0]], dtype=np.float32),
            )
        )

    def test_holdout_keys_from_queries_reads_metric_and_source_keys(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "queries.parquet"
            pd.DataFrame(
                {
                    "key14": ["METRIC00000001", "METRIC00000002"],
                    "source_key14": ["SOURCE00000001", "SOURCE00000002"],
                }
            ).to_parquet(path, index=False)

            keys = holdout_keys_from_queries([path])

        self.assertEqual(
            keys,
            {
                "METRIC00000001",
                "METRIC00000002",
                "SOURCE00000001",
                "SOURCE00000002",
            },
        )

    def test_fingerprint_loss_rewards_matches_over_false_positives(self):
        targets = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        matching = torch.tensor([[8.0, 8.0, -8.0, -8.0]])
        false_positive = torch.tensor([[-8.0, -8.0, 8.0, 8.0]])

        good_loss = fingerprint_loss(matching, targets, pos_weight=5.0)
        bad_loss = fingerprint_loss(false_positive, targets, pos_weight=5.0)

        self.assertLess(float(good_loss), float(bad_loss))


if __name__ == "__main__":
    unittest.main()
