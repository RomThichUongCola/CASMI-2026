import re
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Placeholder trong ví dụ lệnh (python scripts/x.py) — không phải script thật.
_PLACEHOLDERS = {"scripts/x.py"}


class TestNoBrokenScriptRefs(unittest.TestCase):
    def test_claude_md_referenced_scripts_exist(self):
        text = (ROOT / "CLAUDE.md").read_text()
        missing = [
            m
            for m in re.findall(r"scripts/[\w/]+\.py", text)
            if m not in _PLACEHOLDERS
            and not (ROOT / m).exists()
            and not (ROOT / "archive" / m.split("/")[-1]).exists()
        ]
        assert missing == [], f"CLAUDE.md trỏ tới script đã mất: {missing}"

    def test_claude_md_referenced_docs_exist(self):
        text = (ROOT / "CLAUDE.md").read_text()
        missing = [
            m
            for m in re.findall(r"docs/[\w/.-]+\.md", text)
            if not (ROOT / m).exists()
            and not (ROOT / "docs/research" / m.split("/")[-1]).exists()
        ]
        assert missing == [], f"CLAUDE.md trỏ tới doc đã mất: {missing}"


if __name__ == "__main__":
    unittest.main()
