"""Unit tests for build_0505_nistclean.py and index-aligned NIST filtering."""
from __future__ import annotations

import ast
import json
import pathlib
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "kaggle/submit-0505-nistclean"
SRC_NB = "enveda-casmi-stack-npx-e180x-1-1-lb-0-505.ipynb"


class TestBuild0505Nistclean(unittest.TestCase):
    def test_synthetic_index_alignment(self) -> None:
        meta_df = pd.DataFrame({
            "source_library": ["GNPS", "GNPS-NIST14-MATCHES", "MassBank", "gnps-nist-old", "MoNA"],
            "normalized_smiles": ["CCO", "CCN", "CCC", "CCCC", "c1ccccc1"],
            "exact_mass": [46.0419, 45.0578, 44.0626, 58.0783, 78.0470],
        })
        mz_all = np.array([
            [10.0, 20.0],
            [11.0, 21.0],
            [12.0, 22.0],
            [13.0, 23.0],
            [14.0, 24.0],
        ])
        in_all = mz_all * 10.0

        nist_mask = pd.Series(False, index=meta_df.index)
        for col in meta_df.columns:
            if meta_df[col].dtype == object or pd.api.types.is_string_dtype(meta_df[col]):
                if col not in ("normalized_smiles", "smiles", "inchikey", "inchikey14"):
                    nist_mask |= meta_df[col].astype(str).str.contains("nist", case=False, na=False)
        filtered = meta_df.loc[~nist_mask].copy()
        self.assertEqual(int(nist_mask.sum()), 2)
        self.assertEqual(filtered.index.tolist(), [0, 2, 4])

        # Verify surviving rows still index the exact right spectrum arrays
        observed = [(row.normalized_smiles, mz_all[idx].tolist(), in_all[idx].tolist()) for idx, row in filtered.iterrows()]
        self.assertEqual(
            observed,
            [
                ("CCO", [10.0, 20.0], [100.0, 200.0]),
                ("CCC", [12.0, 22.0], [120.0, 220.0]),
                ("c1ccccc1", [14.0, 24.0], [140.0, 240.0]),
            ],
        )

    def test_built_notebook_contract(self) -> None:
        nb_path = OUT_DIR / SRC_NB
        md_path = OUT_DIR / "kernel-metadata.json"
        if not nb_path.is_file():
            self.skipTest("submit-0505-nistclean not built yet")

        nb = json.loads(nb_path.read_text())
        md = json.loads(md_path.read_text())

        self.assertNotIn("id_no", md)
        self.assertEqual(md["id"], "nguynhucng/casmi26-0505-nistclean-v1")
        self.assertEqual(md["title"].lower().replace(" ", "-"), md["id"].split("/")[1])
        self.assertTrue(md["is_private"])
        self.assertTrue(md["enable_gpu"])
        self.assertFalse(md["enable_internet"])
        self.assertNotIn("alexchilton/rdkit-2025-3-6-cp313", md["dataset_sources"])

        cell26 = "".join(nb["cells"][26]["source"])
        self.assertIn("NIST provenance exclusion", cell26)
        self.assertNotIn("reset_index", cell26)
        ast.parse(cell26)


if __name__ == "__main__":
    unittest.main()
