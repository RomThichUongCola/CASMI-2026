import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

import pandas as pd


def _load_overlay():
    path = (
        Path(__file__).resolve().parents[1]
        / "kaggle"
        / "overlays"
        / "class2_honest_mass_prior.py"
    )
    spec = importlib.util.spec_from_file_location(
        "class2_honest_mass_prior",
        path,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class Class2HonestMassPriorOverlayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.overlay = _load_overlay()

    def test_base_plus_engine2_support_moves_only_rank_one(self):
        leader = "CCO"
        replacement = "c1ccccc1"
        replacement_mass = self.overlay._honest_exact_mass(replacement)
        neutral_mass = replacement_mass / (1.0 - 1.5e-6)

        result, audit = self.overlay._apply_honest_mass_prior(
            [leader, replacement, "CCN"],
            {
                "base": [leader, replacement],
                "engine2": [replacement],
            },
            neutral_mass,
            library_max=0.2,
        )

        self.assertEqual(result, [replacement, leader, "CCN"])
        self.assertTrue(audit["leader_move"])
        self.assertEqual(audit["source_count"], 2)
        self.assertEqual(sorted(result), sorted([leader, replacement, "CCN"]))

    def test_pref_tail_and_overflow_do_not_supply_mass_support(self):
        leader = "CCO"
        replacement = "c1ccccc1"
        replacement_mass = self.overlay._honest_exact_mass(replacement)
        neutral_mass = replacement_mass / (1.0 - 1.5e-6)

        result, audit = self.overlay._apply_honest_mass_prior(
            [leader, replacement],
            {
                "base": [leader, replacement],
                "engine2": [],
                "prefusion": [replacement],
                "base_tail": [replacement],
                "fusion_overflow": [replacement],
                "pubchem": [replacement],
            },
            neutral_mass,
            library_max=0.2,
        )

        self.assertEqual(result, [leader, replacement])
        self.assertFalse(audit["leader_move"])
        self.assertEqual(audit["status"], "no_supported_close_candidate")

    def test_library_gate_keeps_leader(self):
        leader = "CCO"
        replacement = "c1ccccc1"
        replacement_mass = self.overlay._honest_exact_mass(replacement)
        neutral_mass = replacement_mass / (1.0 - 1.5e-6)

        result, audit = self.overlay._apply_honest_mass_prior(
            [leader, replacement],
            {"base": [leader, replacement], "engine2": [replacement]},
            neutral_mass,
            library_max=0.95,
        )

        self.assertEqual(result, [leader, replacement])
        self.assertEqual(audit["status"], "library_gate")

    def test_wrapper_updates_submission_and_audit(self):
        leader = "CCO"
        replacement = "c1ccccc1"
        replacement_mass = self.overlay._honest_exact_mass(replacement)
        neutral_mass = replacement_mass / (1.0 - 1.5e-6)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            submission = root / "submission.csv"
            payload = root / "e004_candidate_inputs.json"
            features = root / "features.parquet"
            audit = root / "audit.json"
            pd.DataFrame(
                [{"molecule_id": "m1", "smiles": f"{leader};{replacement}"}]
            ).to_csv(submission, index=False)
            payload.write_text(
                json.dumps(
                    {
                        "engine2": {"m1": {"smiles": [replacement]}},
                        "prefusion": {"m1": [replacement]},
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame(
                [{"molecule_id": "m1", "library_max": 0.2}]
            ).to_parquet(features, index=False)

            with redirect_stdout(io.StringIO()):
                report = self.overlay.apply_c2_honest_mass_prior(
                    submission_path=submission,
                    payload_path=payload,
                    feature_path=features,
                    neutral_masses={"m1": neutral_mass},
                    audit_path=audit,
                )
            output = pd.read_csv(submission, dtype=str)
            written = json.loads(audit.read_text(encoding="utf-8"))

        self.assertEqual(output.loc[0, "smiles"].split(";")[0], replacement)
        self.assertEqual(report["leader_moves"], 1)
        self.assertEqual(written["report"]["leader_moves"], 1)


if __name__ == "__main__":
    unittest.main()
