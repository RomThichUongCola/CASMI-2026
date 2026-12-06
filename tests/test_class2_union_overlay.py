import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "kaggle/overlays/class2_union_tail.py"


class Class2UnionOverlayTest(unittest.TestCase):
    def setUp(self):
        scope = {
            "UNION_PAYLOAD": {
                "prefusion": {"m": ["c1ccccc1", "Oc1ccccc1"]},
                "engine2": {"m": {"smiles": ["Cc1ccccc1"]}},
                "pubchem": {"m": {"pc": ["Oc1ccccc1"]}},
                "base_tail": {"m": ["COc1ccccc1"]},
                "fusion_overflow": {"m": []},
            },
            "UNION_WEIGHTS": {
                "base": 3.0,
                "pref": 1.0,
                "eng": 1.0,
                "pc": 2.0,
                "tail": 1.0,
                "overflow": 1.0,
            },
            "UNION_GLACIER_WEIGHT": 0.5,
            "UNION_REQUIRE_GLACIER": True,
        }
        namespace = dict(scope)
        exec(compile(OVERLAY.read_text(encoding="utf-8"), str(OVERLAY), "exec"), namespace)
        self.rank = namespace["_class2_union_rank"]
        self.mass_prior = namespace["_class2_mass_source_prior"]
        self.exact_mass = namespace["_union_exact_mass"]

    def test_union_adds_candidates_but_preserves_original_rank_one(self):
        result = self.rank(
            "m",
            ["c1ccccc1", "Oc1ccccc1"],
            {"Cc1ccccc1": 10.0, "c1ccccc1": -2.0, "Oc1ccccc1": -1.0, "COc1ccccc1": 0.0},
        )

        self.assertEqual(result[0], "c1ccccc1")
        self.assertIn("Cc1ccccc1", result)
        self.assertIn("COc1ccccc1", result)
        self.assertEqual(len(result), 4)

    def test_union_keeps_the_original_when_glacier_is_missing(self):
        original = ["c1ccccc1", "Oc1ccccc1"]

        result = self.rank("m", original, {})

        self.assertEqual(result, original)

    def test_empty_source_lists_return_mass_audit_when_requested(self):
        original = []

        result, audit = self.rank(
            "missing",
            original,
            {},
            return_audit=True,
        )

        self.assertEqual(result, original)
        self.assertEqual(audit["status"], "no_candidates")
        self.assertFalse(audit["leader_move"])

    def test_missing_glacier_returns_audit_and_original_order(self):
        original = ["c1ccccc1", "Oc1ccccc1"]

        result, audit = self.rank(
            "m",
            original,
            {},
            neutral_mass=100.0,
            return_audit=True,
        )

        self.assertEqual(result, original)
        self.assertEqual(audit["status"], "glacier_missing")
        self.assertFalse(audit["leader_move"])

    def test_source_supported_rank_two_moves_after_an_off_center_leader(self):
        leader = "CCO"
        replacement = "c1ccccc1"
        replacement_mass = self.exact_mass(replacement)
        neutral_mass = replacement_mass / (1.0 - 1.5e-6)
        source_lists = {
            "base": [leader, replacement],
            "pref": [replacement],
            "eng": [replacement],
            "pc": [],
            "tail": [],
            "overflow": [],
        }

        result, audit = self.mass_prior(
            [leader, replacement, "CCN"],
            source_lists,
            neutral_mass,
            library_max=0.2,
        )

        self.assertEqual(result[:2], [replacement, leader])
        self.assertTrue(audit["leader_move"])
        self.assertEqual(audit["source_count"], 2)

    def test_default_prior_searches_the_source_supported_third_candidate(self):
        leader = "CCO"
        unsupported = "CCN"
        replacement = "c1ccccc1"
        replacement_mass = self.exact_mass(replacement)
        neutral_mass = replacement_mass / (1.0 - 1.5e-6)
        source_lists = {
            "base": [leader, unsupported, replacement],
            "pref": [leader],
            "eng": [replacement],
            "pc": [],
            "tail": [],
            "overflow": [],
        }

        result, audit = self.mass_prior(
            [leader, unsupported, replacement],
            source_lists,
            neutral_mass,
            library_max=0.2,
        )

        self.assertEqual(result[0], replacement)
        self.assertEqual(result[2], leader)
        self.assertEqual(result[1], unsupported)
        self.assertEqual(audit["swap_index"], 2)
        self.assertTrue(audit["leader_move"])

    def test_mass_prior_ignores_pref_tail_and_overflow_membership(self):
        leader = "CCO"
        replacement = "c1ccccc1"
        replacement_mass = self.exact_mass(replacement)
        neutral_mass = replacement_mass / (1.0 - 1.5e-6)
        source_lists = {
            "base": [leader, replacement],
            "pref": [replacement],
            "eng": [],
            "pc": [],
            "tail": [replacement],
            "overflow": [replacement],
        }

        result, audit = self.mass_prior(
            [leader, replacement],
            source_lists,
            neutral_mass,
            library_max=0.2,
        )

        self.assertEqual(result, [leader, replacement])
        self.assertFalse(audit["leader_move"])
        self.assertEqual(audit["status"], "no_supported_close_candidate")

    def test_mass_prior_does_not_override_a_strong_library_leader(self):
        leader = "CCO"
        replacement = "c1ccccc1"
        replacement_mass = self.exact_mass(replacement)
        neutral_mass = replacement_mass / (1.0 - 1.5e-6)

        result, audit = self.mass_prior(
            [leader, replacement],
            {"base": [leader, replacement], "pref": [replacement]},
            neutral_mass,
            library_max=0.95,
        )

        self.assertEqual(result, [leader, replacement])
        self.assertEqual(audit["status"], "library_gate")

    def test_overlay_applies_mass_prior_after_union(self):
        leader = "CCO"
        replacement = "c1ccccc1"
        replacement_mass = self.exact_mass(replacement)
        neutral_mass = replacement_mass / (1.0 - 1.5e-6)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            submission_path = root / "submission.csv"
            feature_path = root / "features.parquet"
            audit_path = root / "audit.json"
            pd.DataFrame(
                {
                    "molecule_id": ["m"],
                    "smiles": [f"{leader};{replacement}"],
                }
            ).to_csv(submission_path, index=False)
            pd.DataFrame(
                {
                    "molecule_id": ["m", "m"],
                    "library_max": [0.2, 0.2],
                }
            ).to_parquet(feature_path, index=False)
            scope = {
                "UNION_SUBMISSION_PATH": str(submission_path),
                "UNION_FEATURE_PATH": str(feature_path),
                "UNION_AUDIT_PATH": str(audit_path),
                "UNION_PAYLOAD": {
                    "prefusion": {"m": [replacement]},
                    "engine2": {"m": {"smiles": [replacement]}},
                    "pubchem": {"m": {"pc": []}},
                    "base_tail": {"m": []},
                    "fusion_overflow": {"m": []},
                },
                "UNION_NEUTRAL_MASS": {"m": neutral_mass},
                "GL_SCORES": {"m": {leader: 1.0, replacement: 0.0}},
            }
            exec(
                compile(OVERLAY.read_text(encoding="utf-8"), str(OVERLAY), "exec"),
                scope,
            )

            output = pd.read_csv(submission_path, dtype=str)
            audit = json.loads(audit_path.read_text(encoding="utf-8"))

        self.assertEqual(output.loc[0, "smiles"].split(";")[0], replacement)
        self.assertEqual(audit["report"]["mass_prior_moves"], 1)


if __name__ == "__main__":
    unittest.main()
