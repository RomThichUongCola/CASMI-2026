import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline_sim.stages.s03_final_check import s03


class TestS03(unittest.TestCase):
    def test_pass_and_proof(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "work"
            work.mkdir()
            (work / "submission.csv").write_text("molecule_id,smiles\nc1,C\nc2,CC;CC\n")
            sample = Path(d) / "sample.csv"
            sample.write_text("molecule_id,smiles\nc1,\nc2,\n")
            ctx = s03({"work_dir": str(work), "sample_csv": str(sample)})
            assert ctx["proof"]["rows"] == 2

    def test_too_many_smiles_fails(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "work"
            work.mkdir()
            (work / "submission.csv").write_text("molecule_id,smiles\nc1," + ";".join(["C"] * 26) + "\n")
            sample = Path(d) / "sample.csv"
            sample.write_text("molecule_id,smiles\nc1,\n")
            with self.assertRaises(AssertionError):
                s03({"work_dir": str(work), "sample_csv": str(sample)})


if __name__ == "__main__":
    unittest.main()
