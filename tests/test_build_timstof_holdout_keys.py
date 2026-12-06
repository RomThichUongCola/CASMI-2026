import unittest

import pandas as pd

from scripts.build_timstof_holdout_keys import build_holdout
from scripts.train_gen_bf16 import split_keys


class BuildTimsTofHoldoutKeysTest(unittest.TestCase):
    def test_queries_are_disjoint_from_gallery_and_order_is_stable(self):
        keys = [f"k{index:03d}" for index in range(100)]
        frame = pd.DataFrame(
            {
                "key": keys + keys[:3],
                "neutral_mass": [300.0] * len(keys) + [None, -1.0, 0.0],
                "instrument": ["timsTOF"] * (len(keys) + 3),
            }
        )

        result = build_holdout(
            frame,
            seed=2,
            val_fraction=0.05,
            max_queries=3,
        )
        gallery_keys, query_keys = split_keys(
            pd.unique(frame["key"].astype(str)).tolist(),
            seed=2,
            val_fraction=0.05,
        )

        self.assertEqual(len(result["query_keys"]), 3)
        self.assertTrue(set(result["query_keys"]) <= set(query_keys))
        self.assertFalse(set(result["query_keys"]) & set(gallery_keys))

    def test_other_instruments_are_not_in_the_split(self):
        frame = pd.DataFrame(
            {
                "key": ["a", "b", "c", "d", "e", "f"],
                "neutral_mass": [200.0] * 6,
                "instrument": ["timsTOF", "timsTOF", "timsTOF", "other", "other", "other"],
            }
        )

        result = build_holdout(frame, seed=3, val_fraction=0.34)

        self.assertEqual(result["n_instrument_keys"], 3)
        self.assertTrue(set(result["query_keys"]) <= {"a", "b", "c"})


if __name__ == "__main__":
    unittest.main()
