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


class TestTwoLoggers(unittest.TestCase):
    def test_two_names_write_own_files(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            a = L.get_logger("aaa2", log_dir=tmp)
            b = L.get_logger("bbb2", log_dir=tmp)
            a.info("msg_from_aaa")
            b.info("msg_from_bbb")
            # Đợi flush
            fa = tmp / f"{a}" if False else None
            files = {p.name: p.read_text() for p in tmp.glob("*.log")}
            a_text = "".join(t for n, t in files.items() if "aaa2" in n)
            b_text = "".join(t for n, t in files.items() if "bbb2" in n)
            assert "msg_from_aaa" in a_text, f"aaa log mất message: {files.keys()}"
            assert "msg_from_bbb" in b_text
            assert "msg_from_aaa" not in b_text, "aaa message lọt vào bbb log"
