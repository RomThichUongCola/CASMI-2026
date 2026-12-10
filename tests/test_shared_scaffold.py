import unittest
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.shared.data import load_pairs  # noqa: E402


class TestLoadPairs(unittest.TestCase):
    def test_split_is_key_disjoint_and_val_frac(self):
        df = pd.DataFrame(
            {
                "key": [f"k{i:03d}" for i in range(100)],
                "smiles": ["C"] * 100,
            }
        )
        train_ds, val_ds = load_pairs(df, val_frac=0.05, seed=0)
        train_keys = set(train_ds.frame["key"])
        val_keys = set(val_ds.frame["key"])
        assert len(val_keys) == 5
        assert train_keys.isdisjoint(val_keys)


if __name__ == "__main__":
    unittest.main()
