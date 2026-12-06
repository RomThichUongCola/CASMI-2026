import json
from pathlib import Path
import tempfile
import unittest

from scripts.build_class2_union_variant import build_variant


class Class2UnionVariantBuildTest(unittest.TestCase):
    def test_builder_appends_executable_union_cell_and_updates_kernel_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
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
                    }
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
            output = root / "output"
            overlay = root / "overlay.py"
            overlay.write_text("def _class2_union_apply():\n    return None\n")

            build_variant(source, output, "new/kernel", overlay)

            generated = json.loads((output / "notebook.ipynb").read_text())
            metadata = json.loads((output / "kernel-metadata.json").read_text())
            appended = "".join(generated["cells"][-1]["source"])

        self.assertEqual(metadata["id"], "new/kernel")
        self.assertNotIn("id_no", metadata)
        self.assertIn("run_gl", appended)
        self.assertIn("_class2_union_apply", appended)
        compile(appended, "<class2-union-cell>", "exec")

    def test_builder_normalizes_a_custom_source_code_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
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
                    }
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
            (source / "custom-name.ipynb").write_text(json.dumps(notebook))
            (source / "kernel-metadata.json").write_text(
                json.dumps(
                    {
                        "id": "old/kernel",
                        "title": "old",
                        "code_file": "custom-name.ipynb",
                    }
                )
            )
            output = root / "output"
            overlay = root / "overlay.py"
            overlay.write_text("def _class2_union_apply():\n    return None\n")

            build_variant(source, output, "new/kernel", overlay)

            metadata = json.loads((output / "kernel-metadata.json").read_text())
            generated = json.loads((output / "notebook.ipynb").read_text())

        self.assertEqual(metadata["code_file"], "notebook.ipynb")
        self.assertIn("_class2_union_apply", "".join(generated["cells"][-1]["source"]))

    def test_builder_can_patch_fast_commit_to_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            notebook = {
                "cells": [
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": ["COMMIT_MODE = 'fast'\n"],
                    },
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": ["EXPORTED FROZEN FINAL25\n"],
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
                        "title": "old",
                        "code_file": "notebook.ipynb",
                    }
                )
            )
            output = root / "output"
            overlay = root / "overlay.py"
            overlay.write_text("def _class2_union_apply():\n    return None\n")

            build_variant(
                source,
                output,
                "new/kernel",
                overlay,
                commit_mode="smoke",
            )

            generated = json.loads((output / "notebook.ipynb").read_text())
            first_cell = "".join(generated["cells"][0]["source"])

        self.assertIn("COMMIT_MODE = 'smoke'", first_cell)
        self.assertNotIn("COMMIT_MODE = 'fast'", first_cell)

    def test_builder_can_force_the_union_library_gate_for_a_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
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
                    }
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
                        "title": "old",
                        "code_file": "notebook.ipynb",
                    }
                )
            )
            output = root / "output"
            overlay = root / "overlay.py"
            overlay.write_text("def _class2_union_apply():\n    return None\n")

            build_variant(
                source,
                output,
                "new/kernel",
                overlay,
                union_library_tau=1.1,
            )

            generated = json.loads((output / "notebook.ipynb").read_text())
            appended = "".join(generated["cells"][-1]["source"])

        self.assertTrue(appended.startswith("UNION_LIBRARY_TAU = 1.1\n"))


if __name__ == "__main__":
    unittest.main()
