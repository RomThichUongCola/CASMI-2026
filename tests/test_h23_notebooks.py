"""Verification tests for H23a / H23b / H23c notebooks built on verified 0.532 base."""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
import unittest
from pathlib import Path

KAGGLE_1MB = 1_048_576
VARIANTS = [
    ("kaggle/phase-h23a-0532-surgical-neg", 31),
    ("kaggle/phase-h23b-0532-keep1-h21b", 32),
    ("kaggle/phase-h23c-0532-generalized", 32),
    ("kaggle/phase-h23d-0532-posneg-unanimous", 32),
    ("kaggle/phase-h23e-0532-pos-only-unanimous", 32),
    ("kaggle/phase-h23f-0532-physics-heavy", 32),
]


def _unpack_h23_cell(nb: dict) -> str:
    src = "".join(nb["cells"][42]["source"])
    m_blob = re.search(r"b85decode\((['\"])(.+?)\1\)", src)
    m_hash = re.search(r"hexdigest\(\) == (['\"])([0-9a-f]{64})\1", src)
    assert m_blob and m_hash, "Missing lzma+b85+sha256 wrapper in cell 42"
    raw = lzma.decompress(base64.b85decode(m_blob.group(2)))
    assert hashlib.sha256(raw).hexdigest() == m_hash.group(2), "SHA-256 mismatch"
    return raw.decode("utf-8")


class TestH23Notebooks(unittest.TestCase):
    def test_notebook_structure_size_and_ast(self) -> None:
        for nb_dir, expected_ds in VARIANTS:
            with self.subTest(nb_dir=nb_dir):
                p = Path(nb_dir) / "notebook.ipynb"
                meta_p = Path(nb_dir) / "kernel-metadata.json"
                self.assertTrue(p.exists() and meta_p.exists())
                self.assertLess(p.stat().st_size, KAGGLE_1MB)

                nb = json.loads(p.read_text())
                meta = json.loads(meta_p.read_text())
                self.assertEqual(len(nb["cells"]), 44)
                self.assertEqual(len(meta["dataset_sources"]), expected_ds)
                self.assertTrue(meta["enable_gpu"])
                self.assertFalse(meta["enable_internet"])
                self.assertTrue(meta["is_private"])

                ast.parse("".join(nb["cells"][42]["source"]))
                inner = _unpack_h23_cell(nb)
                ast.parse(inner)

                self.assertIn("FAIL-CLOSED", inner)
                self.assertIn("LIB_MAX", inner)
                self.assertIn("0.80", inner)
                self.assertNotIn("lgbm_ranker", inner)
                self.assertNotIn("LogisticRegression", inner)
                self.assertNotIn("submission_pre_npx", inner)

    def test_h23b_never_touches_rank1(self) -> None:
        nb = json.loads(Path("kaggle/phase-h23b-0532-keep1-h21b/notebook.ipynb").read_text())
        inner = _unpack_h23_cell(nb)
        self.assertIn("assert res[0] == top[0]", inner)
        self.assertIn("res = [res[0], best_s] + res[1:24]", inner)

    def test_h23c_has_adduct_proxy_and_tautomer_dedup(self) -> None:
        nb = json.loads(Path("kaggle/phase-h23c-0532-generalized/notebook.ipynb").read_text())
        inner = _unpack_h23_cell(nb)
        self.assertIn("FIORA_POS_PROXY", inner)
        self.assertIn("FIORA_NEG_PROXY", inner)
        self.assertIn("TautomerEnumerator", inner)
        self.assertIn("_z_rrf", inner)


if __name__ == "__main__":
    unittest.main()
