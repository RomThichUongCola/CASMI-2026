"""Smoke gate pipeline_sim: submission.csv sim phải byte-exact với reference.

Reference lấy từ Kaggle smoke kernel output (12 visible molecules) — fixture
pipeline_sim/tests/fixtures/reference_smoke12.csv. Nếu fixture chưa có, test
skip với chỉ dẫn rõ ràng (không PASS giả).
"""
import filecmp
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIXTURE = ROOT / "pipeline_sim" / "tests" / "fixtures" / "reference_smoke12.csv"


_HAS_KAGGLE_INPUTS = Path("/kaggle/input").exists()


@unittest.skipUnless(
    FIXTURE.exists() and _HAS_KAGGLE_INPUTS,
    "Chưa có reference_smoke12.csv (kaggle kernels output → fixture) hoặc "
    "không có /kaggle/input mounts — chỉ chạy được trên Kaggle",
)
class TestByteIdenticalSmoke(unittest.TestCase):
    def test_submission_csv_byte_identical(self):
        import subprocess

        out = ROOT / "pipeline_sim" / "cache" / "_smoke12"
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [str(ROOT / ".venv/bin/python"), "-m", "pipeline_sim.run",
             "upto=s03_final_check", "ctx.cache_dir=" + str(out),
             "ctx.sample_csv=data/raw/sample_submission.csv"],
            cwd=str(ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        sim = out / "work" / "submission.csv"
        assert filecmp.cmp(sim, FIXTURE, shallow=False), "submission khác reference"


if __name__ == "__main__":
    unittest.main()
