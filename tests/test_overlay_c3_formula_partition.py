import hashlib
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from kaggle.overlays.c3_formula_partition import _apply_frame, _apply_from_kaggle


class C3FormulaPartitionOverlayTest(unittest.TestCase):
    def test_matching_formulas_move_first_without_dropping_candidates(self):
        submission = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "smiles": ["CC;CCO;CO"],
            }
        )
        formulas = pd.DataFrame(
            {
                "molecule_id": ["m1", "m1"],
                "formula_rank": [1, 2],
                "formula": ["C2H6O", "CH4O"],
            }
        )

        revised, rows = _apply_frame(submission, formulas, top_k=2)

        self.assertEqual(revised.loc[0, "smiles"], "CCO;CO;CC")
        self.assertEqual(rows[0]["status"], "changed")
        self.assertEqual(rows[0]["n_before"], 3)
        self.assertEqual(rows[0]["n_after"], 3)
        self.assertEqual(rows[0]["matched"], 2)
        self.assertTrue(rows[0]["candidate_multiset_unchanged"])
        self.assertTrue(rows[0]["top1_changed"])

    def test_missing_formula_row_is_a_noop(self):
        submission = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "smiles": ["CC;CCO"],
            }
        )
        formulas = pd.DataFrame(
            {
                "molecule_id": ["m2"],
                "formula_rank": [1],
                "formula": ["C2H6O"],
            }
        )

        revised, rows = _apply_frame(submission, formulas, top_k=5)

        self.assertEqual(revised.loc[0, "smiles"], "CC;CCO")
        self.assertEqual(rows[0]["status"], "no_formula")
        self.assertTrue(rows[0]["candidate_multiset_unchanged"])
        self.assertFalse(rows[0]["top1_changed"])

    def test_invalid_candidate_keeps_the_original_row(self):
        submission = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "smiles": ["not-a-smiles;CCO"],
            }
        )
        formulas = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "formula_rank": [1],
                "formula": ["C2H6O"],
            }
        )

        revised, rows = _apply_frame(submission, formulas, top_k=5)

        self.assertEqual(revised.loc[0, "smiles"], "not-a-smiles;CCO")
        self.assertEqual(rows[0]["status"], "invalid_candidate")
        self.assertTrue(rows[0]["candidate_multiset_unchanged"])
        self.assertFalse(rows[0]["top1_changed"])

    def test_top_k_filters_formula_ranks(self):
        submission = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "smiles": ["CC;CCO;CO"],
            }
        )
        formulas = pd.DataFrame(
            {
                "molecule_id": ["m1", "m1"],
                "formula_rank": [1, 2],
                "formula": ["C2H6", "CH4O"],
            }
        )

        revised, _rows = _apply_frame(submission, formulas, top_k=1)

        self.assertEqual(revised.loc[0, "smiles"], "CC;CCO;CO")

    def test_top1_change_is_recorded_without_changing_multiset(self):
        submission = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "smiles": ["CC;CCO;CO"],
            }
        )
        formulas = pd.DataFrame(
            {
                "molecule_id": ["m1", "m1"],
                "formula_rank": [1, 2],
                "formula": ["C2H6O", "CH4O"],
            }
        )

        _revised, rows = _apply_frame(submission, formulas, top_k=2)

        self.assertTrue(rows[0]["candidate_multiset_unchanged"])
        self.assertTrue(rows[0]["top1_changed"])

    def test_runtime_audit_records_hashes_and_multiset_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            submission_path = root / "submission.csv"
            formula_path = root / "formula_partition.parquet"
            submission_path.write_text(
                "molecule_id,smiles\nm1,CC;CCO;CO\n",
                encoding="utf-8",
            )
            control = submission_path.read_bytes()
            pd.DataFrame(
                {
                    "molecule_id": ["m1", "m1"],
                    "formula_rank": [1, 2],
                    "formula": ["C2H6O", "CH4O"],
                }
            ).to_parquet(formula_path, index=False)

            report = _apply_from_kaggle(
                submission_path=submission_path,
                formula_paths=[formula_path],
                audit_path=root / "audit.json",
            )

            self.assertEqual(report["status"], "applied")
            self.assertEqual(
                report["control_sha256"],
                hashlib.sha256(control).hexdigest(),
            )
            self.assertEqual(
                report["submission_sha256"],
                hashlib.sha256(submission_path.read_bytes()).hexdigest(),
            )
            self.assertTrue(report["candidate_multiset_unchanged"])
            self.assertEqual(report["top1_changed"], 1)
            final = pd.read_csv(submission_path).loc[0, "smiles"]
            self.assertEqual(final, "CCO;CO;CC")

    def test_runtime_failure_restores_control_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            submission_path = root / "submission.csv"
            formula_path = root / "formula_partition.parquet"
            submission_path.write_text(
                "molecule_id,smiles\nm1,CC;CCO\n",
                encoding="utf-8",
            )
            control = submission_path.read_bytes()
            pd.DataFrame({"wrong": [1]}).to_parquet(
                formula_path,
                index=False,
            )

            report = _apply_from_kaggle(
                submission_path=submission_path,
                formula_paths=[formula_path],
                audit_path=root / "audit.json",
            )

            self.assertEqual(report["status"], "failed")
            self.assertFalse(report["candidate_multiset_unchanged"])
            self.assertEqual(report["control_sha256"], report["submission_sha256"])
            self.assertEqual(submission_path.read_bytes(), control)


if __name__ == "__main__":
    unittest.main()
