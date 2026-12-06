import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_c3_runtime_variant import build_variant


class BuildC3RuntimeVariantTest(unittest.TestCase):
    def test_normalizes_source_notebook_and_appends_runtime_overlay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            notebook = {
                "cells": [{"cell_type": "code", "source": ["BASE = 1\n"]}],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
            (source / "source-name.ipynb").write_text(
                json.dumps(notebook),
                encoding="utf-8",
            )
            (source / "kernel-metadata.json").write_text(
                json.dumps(
                    {
                        "id": "old/id",
                        "title": "old",
                        "code_file": "source-name.ipynb",
                        "dataset_sources": ["old/data"],
                    }
                ),
                encoding="utf-8",
            )
            overlay = root / "overlay.py"
            overlay.write_text("RUNTIME = 1\n", encoding="utf-8")
            output = root / "output"

            build_variant(
                source,
                output,
                overlay=overlay,
                kernel_id="new/runtime",
                dataset="new/runtime-data",
            )

            built = json.loads(
                (output / "notebook.ipynb").read_text(encoding="utf-8")
            )
            metadata = json.loads(
                (output / "kernel-metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(built["cells"]), 2)
            self.assertEqual(built["cells"][-1]["source"], ["RUNTIME = 1\n"])
            self.assertFalse((output / "source-name.ipynb").exists())
            self.assertEqual(metadata["code_file"], "notebook.ipynb")
            self.assertEqual(metadata["id"], "new/runtime")
            self.assertEqual(
                metadata["dataset_sources"],
                ["old/data", "new/runtime-data"],
            )


if __name__ == "__main__":
    unittest.main()
