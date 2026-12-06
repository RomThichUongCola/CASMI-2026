import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.c3_evidence_export import export_evidence


class C3EvidenceExportTest(unittest.TestCase):
    def test_export_preserves_submission_and_writes_candidate_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            submission = pd.DataFrame(
                {
                    "molecule_id": ["m1", "m2"],
                    "smiles": ["CC;CCC", "CCCC"],
                }
            )
            submission.to_csv(root / "submission.csv", index=False)
            original = (root / "submission.csv").read_bytes()

            identity = {
                "CC": ("KEY_A", (("C", 2),)),
                "CCC": ("KEY_B", (("C", 3),)),
                "CCCC": ("KEY_C", (("C", 4),)),
            }

            def metric_identity(smiles):
                return identity.get(smiles)

            def metric_fusion(first, second, identity_fn, alpha=0.6, offset=3.0, limit=40):
                scores = {}
                for candidates, weight in ((first, 1.0), (second, alpha)):
                    seen = set()
                    for smiles in candidates:
                        key = identity_fn(smiles)
                        if key is not None and key not in seen:
                            seen.add(key)
                            scores[key] = scores.get(key, 0.0) + weight / (offset + len(seen))
                ordered = sorted(scores, key=lambda key: -scores[key])[:limit]
                return [next(s for s in first + second if identity_fn(s) == key) for key in ordered], [scores[k] for k in ordered], 0

            scope = {
                "te": pd.DataFrame({"molecule_id": ["m1", "m2"]}),
                "metric_identity": metric_identity,
                "metric_fusion": metric_fusion,
                "BASE": {
                    "m1": (["CC", "CCC"], ["KEY_A", "KEY_B"], 0.2, [0.9, 0.8], ["C2H6", "C3H8"]),
                    "m2": (["CCCC"], ["KEY_C"], 0.7, [0.6], ["C4H10"]),
                },
                "PREFUSION_LISTS": {"m1": ["CC", "CCC"], "m2": ["CCCC"]},
                "ENG": {
                    "m1": {"smiles": ["CCC"], "keys": ["KEY_B"]},
                    "m2": {"smiles": [], "keys": []},
                },
                "PC": {
                    "m1": {
                        "pc": ["CCC"],
                        "pc_keys": ["KEY_B"],
                        "promotion_evidence": {"KEY_B": {"S": 2.2, "pop": 3.0, "raw_fz": 100.0}},
                    }
                },
                "BASE_TAIL_CANDIDATES": {"m1": ["CC", "CCC"]},
                "FUSION_OVERFLOW": {"m1": ["CCC"]},
                "ICE_SCORES": {"m1": {"CCC": 0.4}},
                "GL_SCORES": {"m1": {"CCC": 0.8}},
                "gl_of": lambda mid: {"CCC": 0.8} if mid == "m1" else {},
                "N1_GL_MIDS": {"m1"},
                "ALPHA": 0.6,
                "KRR": 3.0,
            }

            result = export_evidence(scope, root)

            self.assertEqual((root / "submission.csv").read_bytes(), original)
            self.assertTrue((root / "frozen_candidate_evidence.parquet").is_file())
            self.assertTrue((root / "c3proxy_export_manifest.json").is_file())
            self.assertEqual(len(result), 3)
            self.assertEqual(
                result.loc[result["smiles"] == "CCC", "engine2_rank"].iloc[0],
                1,
            )
            self.assertEqual(
                result.loc[result["smiles"] == "CCC", "pubchem_rank"].iloc[0],
                1,
            )
            self.assertEqual(
                result.loc[result["smiles"] == "CCC", "fusion_overflow_rank"].iloc[0],
                1,
            )
            self.assertEqual(
                result.loc[result["smiles"] == "CCC", "source_count"].iloc[0],
                6,
            )
            self.assertAlmostEqual(
                result.loc[result["smiles"] == "CCC", "popularity"].iloc[0],
                3.0,
            )
            manifest = json.loads(
                (root / "c3proxy_export_manifest.json").read_text()
            )
            self.assertEqual(manifest["rows"], 3)
            self.assertEqual(manifest["molecules"], 2)


if __name__ == "__main__":
    unittest.main()
