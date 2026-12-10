"""Test s01_runner_baseline — chỉ test cơ chế stage, không chạy pipeline thật (nặng).

Chạy thật được kiểm bằng smoke gate (Task 12) trên 12 visible molecules.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline_sim import registry  # noqa: E402
from pipeline_sim.stages.s01_runner_baseline import build_runner_cmd  # noqa: E402


class TestS01RunnerBaseline(unittest.TestCase):
    def test_registered(self):
        from pipeline_sim.registry import names

        self.assertIn("s01_runner_baseline", names())

    def test_build_runner_cmd(self):
        cmd, log, _stream = build_runner_cmd(
            code_dir=Path("/tmp/p2s_code"),
            frozen=Path("/tmp/p2s_code/frozen_0465.ipynb"),
            sha="a" * 64,
            work=Path("/tmp/work"),
        )
        assert cmd[0].endswith("python") or "python" in str(cmd[0])
        assert "runner.py" in str(cmd[1])
        assert str(Path("/tmp/p2s_code/frozen_0465.ipynb")) in [str(c) for c in cmd]
        assert log.name == "submission_pipeline.log"


if __name__ == "__main__":
    unittest.main()
