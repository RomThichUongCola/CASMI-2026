import tempfile
import unittest
from pathlib import Path

import src.casmi.log as L


class TestLogHelper(unittest.TestCase):
    def test_get_logger_returns_loguru_and_writes(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            lg = L.get_logger("t1", log_dir=tmp)
            lg.info("hello")
            assert any(p.name.endswith(".log") for p in tmp.iterdir())

    def test_get_logger_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            lg1 = L.get_logger("t2", log_dir=tmp)
            lg2 = L.get_logger("t2", log_dir=tmp)
            assert lg1 is lg2

    def test_get_logger_writes_message(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            lg = L.get_logger("t3", log_dir=tmp)
            lg.info("msg_xyz")
            text = "\n".join(p.read_text() for p in tmp.glob("*.log"))
            assert "msg_xyz" in text


if __name__ == "__main__":
    unittest.main()
