"""Unit tests for fast build_np_superpool.py."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

import pandas as pd

from scripts.build_np_superpool import build_superpool


class TestBuildNPSuperpool(unittest.TestCase):
    def test_smoke_build_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            lotus_p = d / "candidates_lotus.parquet"
            coco_p = d / "coconut_structures.parquet"
            tr_p = d / "structures.parquet"

            pd.DataFrame({
                "inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
                "smiles": ["C1CCCCC1O", "CCCCO"],
                "formula": ["C6H12O", "C4H10O"],
                "monoisotopic_mass": [100.0888, 74.0732],
            }).to_parquet(lotus_p, index=False)

            pd.DataFrame({
                "key": ["AAAAAAAAAAAAAA", "CCCCCCCCCCCCCC"],
                "smiles": ["C1CCCCC1O", "c1ccccc1N"],
                "formula": ["C6H12O", "C6H7N"],
                "exact_mass": [100.0888, 93.0578],
                "n_heavy": [7, 7],
            }).to_parquet(coco_p, index=False)

            pd.DataFrame({
                "inchikey14": ["DDDDDDDDDDDDDD"],
                "scorer_key": ["DDDDDDDDDDDDDD"],
                "smiles": ["CCCCN"],
                "formula": ["C4H11N"],
                "mono_mass": [73.0891],
                "n_heavy": [5],
                "libs": ["gnps"],
            }).to_parquet(tr_p, index=False)

            out_p = build_superpool(
                {"lotus": lotus_p, "coconut_pq": coco_p, "train_structs": tr_p},
                d / "out",
            )
            df = pd.read_parquet(out_p)
            self.assertEqual(len(df), 4)
            self.assertTrue(df["exact_mass"].is_monotonic_increasing)

            row_a = df[df["scorer_key"] == "AAAAAAAAAAAAAA"].iloc[0]
            self.assertTrue(row_a["in_lotus"])
            self.assertTrue(row_a["in_coconut"])
            self.assertTrue(row_a["is_np_core"])
            self.assertEqual(row_a["n_sources"], 2)


if __name__ == "__main__":
    unittest.main()
