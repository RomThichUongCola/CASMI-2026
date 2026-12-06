import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class BuildC3ProxyNotebookTest(unittest.TestCase):
    def test_generated_notebook_exports_evidence_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                **os.environ,
                "PROXY_TAG": "c3export-test",
                "PROXY_OUT": str(Path(tmp) / "kernel"),
                "C3P_ID": "nguynhucng/casmi26-ho-c3export-test",
            }
            subprocess.run(
                [sys.executable, "-I", "scripts/build_c3proxy_notebook.py"],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            notebook = json.loads(
                (Path(tmp) / "kernel" / "notebook.ipynb").read_text()
            )
            sources = [
                "".join(cell["source"])
                for cell in notebook["cells"]
                if cell["cell_type"] == "code"
            ]
            export_cells = [
                index
                for index, source in enumerate(sources)
                if "export_evidence(globals()" in source
            ]
            score_cells = [
                index
                for index, source in enumerate(sources)
                if "recall25" in source and "n_mol" in source
            ]
            cleanup_cells = [
                index
                for index, source in enumerate(sources)
                if "_heavy = ('ice_site'" in source
            ]
            self.assertEqual(len(export_cells), 1)
            self.assertEqual(len(score_cells), 1)
            self.assertEqual(len(cleanup_cells), 1)
            self.assertGreater(export_cells[0], cleanup_cells[0])
            self.assertLess(export_cells[0], score_cells[0])


if __name__ == "__main__":
    unittest.main()
