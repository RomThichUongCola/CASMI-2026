from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scripts.train_marlin_fp_head import (
    binary_tanimoto,
    filter_training_frame,
    pack_morgan_fingerprints,
    split_frame_by_key,
)


class FilterTrainingFrameTests(unittest.TestCase):
    def test_excludes_keys_and_nist_sources(self) -> None:
        frame = pd.DataFrame(
            {
                "key": ["KEEP", "PROXY", "NIST", "PLUSKAL"],
                "source": [
                    "enveda-180",
                    "gnps",
                    "MassBankNIST.msp",
                    "pluskal_ms2",
                ],
            }
        )

        filtered = filter_training_frame(
            frame,
            excluded_keys={"PROXY"},
            excluded_source_terms=("nist", "pluskal_ms2"),
        )

        self.assertEqual(filtered["key"].tolist(), ["KEEP"])

    def test_missing_source_column_still_accepts_key_filter(self) -> None:
        frame = pd.DataFrame({"key": ["KEEP", "DROP"]})

        filtered = filter_training_frame(frame, excluded_keys={"DROP"})

        self.assertEqual(filtered["key"].tolist(), ["KEEP"])

    def test_preserves_embedding_source_row_after_filtering(self) -> None:
        frame = pd.DataFrame(
            {
                "key": ["KEEP0", "DROP", "KEEP2"],
                "source": ["enveda-180"] * 3,
            }
        )

        filtered = filter_training_frame(frame, excluded_keys={"DROP"})

        self.assertEqual(filtered["_source_index"].tolist(), [0, 2])


class SplitFrameByKeyTests(unittest.TestCase):
    def test_split_preserves_rows_without_key_overlap(self) -> None:
        frame = pd.DataFrame(
            {
                "key": [f"K{index:02d}" for index in range(10)],
                "smiles": ["C"] * 10,
            }
        )

        train, validation = split_frame_by_key(
            frame,
            val_fraction=0.2,
            seed=7,
        )

        self.assertEqual(len(train) + len(validation), len(frame))
        self.assertEqual(validation["key"].nunique(), 2)
        self.assertFalse(
            set(train["key"]).intersection(set(validation["key"]))
        )

    def test_split_rejects_fraction_that_leaves_a_side_empty(self) -> None:
        frame = pd.DataFrame({"key": ["K0", "K1"], "smiles": ["C", "CC"]})

        with self.assertRaises(ValueError):
            split_frame_by_key(frame, val_fraction=0.0, seed=0)
        with self.assertRaises(ValueError):
            split_frame_by_key(frame, val_fraction=1.0, seed=0)


class FingerprintTests(unittest.TestCase):
    def test_binary_tanimoto_matches_hand_computed_values(self) -> None:
        predictions = np.asarray(
            [
                [1, 1, 0, 0],
                [1, 0, 0, 0],
            ],
            dtype=np.uint8,
        )
        targets = np.asarray(
            [
                [1, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.uint8,
        )

        score = binary_tanimoto(predictions, targets)

        self.assertEqual(score, 0.25)

    def test_pack_morgan_fingerprints_is_row_aligned_and_deterministic(
        self,
    ) -> None:
        packed = pack_morgan_fingerprints(["CCO", "CCO"], bits=4096)

        self.assertEqual(packed.shape, (2, 512))
        self.assertEqual(packed.dtype, np.uint8)
        np.testing.assert_array_equal(packed[0], packed[1])

    def test_pack_morgan_fingerprints_rejects_invalid_smiles(self) -> None:
        with self.assertRaises(ValueError):
            pack_morgan_fingerprints(["not-a-smiles"], bits=4096)


if __name__ == "__main__":
    unittest.main()
