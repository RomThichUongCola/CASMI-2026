import json
import tempfile
import unittest
from pathlib import Path

import base64
import hashlib
import lzma

from pipeline_sim.stages.s00_materialise import materialise_modules


def _make_blob(body: str) -> str:
    return (
        lzma.compress(body.encode()).hex()
        if False
        else base64.b85encode(lzma.compress(body.encode())).decode()
    )


class TestMaterialise(unittest.TestCase):
    def test_correct_pin_writes_modules_and_pinverified(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            body = "X = 1\n"
            blob = _make_blob(body)
            sha = hashlib.sha256(body.encode()).hexdigest()
            pins = {"m.py": {"sha": sha, "blob": blob}}
            meta = materialise_modules(pins, out)
            f = out / "m.py"
            assert f.read_text() == body
            pv = json.loads((out / "PINVERIFIED.json").read_text())
            assert pv["m.py"] == sha
            assert meta["files"] == ["m.py"]

    def test_wrong_pin_raises(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            body = "X = 1\n"
            blob = _make_blob(body)
            pins = {"m.py": {"sha": "0" * 64, "blob": blob}}
            try:
                materialise_modules(pins, out)
            except AssertionError as e:
                assert "m.py" in str(e)
            else:
                raise AssertionError("pin sai phải raise")


if __name__ == "__main__":
    unittest.main()
