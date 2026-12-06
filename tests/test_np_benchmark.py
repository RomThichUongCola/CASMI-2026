"""Unit tests for the Natural-Product Benchmark Suite."""
from __future__ import annotations

import json
import pathlib
import unittest

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
BM_DIR = ROOT / "artifacts/np_benchmark"


class TestNPBenchmark(unittest.TestCase):
    def test_benchmark_zero_leakage_and_shapes(self) -> None:
        mpath = BM_DIR / "manifest.json"
        if not mpath.is_file():
            self.skipTest("np_benchmark not generated yet")

        m = json.loads(mpath.read_text())
        self.assertEqual(m["assertions"]["c2_c3_key_overlap"], 0)
        self.assertEqual(m["assertions"]["c2_c3_scaffold_overlap"], 0)
        self.assertEqual(m["assertions"]["c3_proxy_overlap_in_splits"], 0)
        self.assertEqual(m["assertions"]["dimer_adducts_in_c2_c3"], 0)
        self.assertEqual(m["assertions"]["e180_only_in_np_universe"], 0)

        c2 = pd.read_parquet(BM_DIR / "np_class2_strict_mols.parquet")
        c3 = pd.read_parquet(BM_DIR / "np_class3_strict_mols.parquet")
        self.assertEqual(len(c2), 1500)
        self.assertEqual(len(c3), 500)
        self.assertEqual(set(c3["fold_scaffold"].unique()), {4})
        self.assertEqual(len(set(c2["scorer_key"]) & set(c3["scorer_key"])), 0)
        self.assertEqual(len(set(c2["scaffold_group"]) & set(c3["scaffold_group"])), 0)

        for f in range(5):
            self.assertEqual(int((c2["fold_identity"] == f).sum()), 300)


if __name__ == "__main__":
    unittest.main()
