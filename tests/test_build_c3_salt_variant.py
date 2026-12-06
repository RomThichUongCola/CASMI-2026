import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_c3_salt_variant import build_variant


class BuildC3SaltVariantTest(unittest.TestCase):
    def test_appends_overlay_and_attaches_salt_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            destination = root / "destination"
            source.mkdir()
            notebook = {
                "cells": [
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": ["print('base')\n"],
                    }
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
            (source / "notebook.ipynb").write_text(
                json.dumps(notebook),
                encoding="utf-8",
            )
            metadata = {
                "id": "owner/base",
                "id_no": 123,
                "title": "base",
                "code_file": "notebook.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": False,
                "dataset_sources": ["owner/existing"],
                "kernel_sources": [],
                "competition_sources": ["competition"],
            }
            (source / "kernel-metadata.json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )

            build_variant(
                source,
                destination,
                kernel_id="owner/c3salt",
                dataset_source="owner/salt",
            )

            built_notebook = json.loads(
                (destination / "notebook.ipynb").read_text(encoding="utf-8")
            )
            built_metadata = json.loads(
                (destination / "kernel-metadata.json").read_text(encoding="utf-8")
            )

        self.assertEqual(len(built_notebook["cells"]), 2)
        self.assertIn(
            "apply_c3_salt_tail",
            "".join(built_notebook["cells"][-1]["source"]),
        )
        self.assertEqual(built_metadata["id"], "owner/c3salt")
        self.assertNotIn("id_no", built_metadata)
        self.assertEqual(
            built_metadata["dataset_sources"],
            ["owner/existing", "owner/salt"],
        )


if __name__ == "__main__":
    unittest.main()
