import tempfile
import time
import unittest
from pathlib import Path

from pipeline_sim.cache import stage_key


class TestStageKey(unittest.TestCase):
    def test_different_config_different_key(self):
        k1 = stage_key("s00", {"a": 1}, [])
        k2 = stage_key("s00", {"a": 2}, [])
        assert k1 != k2

    def test_same_config_same_inputs_same_key(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "in.parquet"
            f.write_bytes(b"x")
            k1 = stage_key("s00", {"a": 1}, [str(f)])
            time.sleep(1.1)  # mtime tăng thêm 1s (mtime granularity thấp)
            k2 = stage_key("s00", {"a": 1}, [str(f)])
            assert k1 == k2

    def test_changed_input_changes_key(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "in.parquet"
            f.write_bytes(b"x")
            k1 = stage_key("s00", {"a": 1}, [str(f)])
            f.write_bytes(b"xy")
            k2 = stage_key("s00", {"a": 1}, [str(f)])
            assert k1 != k2

    def test_different_stage_different_key(self):
        assert stage_key("s00", {}, []) != stage_key("s01", {}, [])


if __name__ == "__main__":
    unittest.main()
