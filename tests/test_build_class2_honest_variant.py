import json
from pathlib import Path
import tempfile
import unittest

from scripts.build_class2_honest_variant import build_variant


class Class2HonestVariantBuildTest(unittest.TestCase):
    def _write_source(self, root: Path) -> Path:
        source = root / "source"
        source.mkdir()
        notebook = {
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": ["EXPORTED FROZEN FINAL25\n"],
                },
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": ["_class2_union_apply()\n"],
                },
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        (source / "notebook.ipynb").write_text(json.dumps(notebook))
        (source / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": "old/kernel",
                    "id_no": 123,
                    "title": "old",
                    "code_file": "notebook.ipynb",
                }
            )
        )
        return source

    def test_builder_disables_union_prior_and_appends_honest_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._write_source(root)
            output = root / "output"
            overlay = root / "overlay.py"
            overlay.write_text("def _apply_from_kaggle():\n    return None\n")

            build_variant(source, output, "new/kernel", overlay)

            generated = json.loads((output / "notebook.ipynb").read_text())
            metadata = json.loads((output / "kernel-metadata.json").read_text())
            union_cell = "".join(generated["cells"][1]["source"])
            appended = "".join(generated["cells"][-1]["source"])

        self.assertEqual(metadata["id"], "new/kernel")
        self.assertNotIn("id_no", metadata)
        self.assertTrue(union_cell.startswith("UNION_MASS_MIN_SOURCES = 99\n"))
        self.assertIn("_class2_union_apply", union_cell)
        self.assertIn("_apply_from_kaggle", appended)
        compile(appended, "<honest-cell>", "exec")

    def test_builder_normalizes_a_custom_code_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._write_source(root)
            custom = source / "custom-name.ipynb"
            (source / "notebook.ipynb").replace(custom)
            metadata = json.loads(
                (source / "kernel-metadata.json").read_text()
            )
            metadata["code_file"] = "custom-name.ipynb"
            (source / "kernel-metadata.json").write_text(json.dumps(metadata))

            output = root / "output"
            overlay = root / "overlay.py"
            overlay.write_text("def _apply_from_kaggle():\n    return None\n")
            build_variant(source, output, "new/kernel", overlay)

            generated = json.loads((output / "notebook.ipynb").read_text())
            written = json.loads(
                (output / "kernel-metadata.json").read_text()
            )

        self.assertEqual(written["code_file"], "notebook.ipynb")
        self.assertEqual(len(generated["cells"]), 3)

    def test_builder_rejects_duplicate_or_missing_anchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._write_source(root)
            notebook_path = source / "notebook.ipynb"
            notebook = json.loads(notebook_path.read_text())
            notebook["cells"][0]["source"] = [
                "EXPORTED FROZEN FINAL25\n",
                "EXPORTED FROZEN FINAL25\n",
            ]
            notebook_path.write_text(json.dumps(notebook))
            overlay = root / "overlay.py"
            overlay.write_text("def _apply_from_kaggle():\n    return None\n")

            with self.assertRaisesRegex(ValueError, "anchor"):
                build_variant(source, root / "output", "new/kernel", overlay)

            notebook["cells"][0]["source"] = ["no anchor\n"]
            notebook_path.write_text(json.dumps(notebook))
            with self.assertRaisesRegex(ValueError, "anchor"):
                build_variant(source, root / "output", "new/kernel", overlay)


if __name__ == "__main__":
    unittest.main()
