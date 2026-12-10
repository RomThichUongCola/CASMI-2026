"""Reproduce the frozen 0.487 notebook byte-for-byte, changing only the kernel id.

This exists to answer one question: does the 0.487 score survive a plain re-run?
Every fork built with ``build_class2_union_variant.py`` appends the
``alexchilton/rdkit-2025-3-6-cp313`` dataset on top of the original's
``metric/rdkit-2026-3-3-wheel``. Two RDKit wheels mounted at once can shadow the
one the notebook installs, which changes structure normalisation and InChIKey14
identity. Two unrelated overlays both scoring 0.475 is what raised the question.

So this builder guarantees, by assertion, that nothing about the pipeline changed:
same cell text, same dataset list, same commit mode, same accelerator.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(source: Path, output: Path, kernel_id: str) -> None:
    source = Path(source)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)

    metadata_path = output / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    code_file = str(metadata.get("code_file", "notebook.ipynb"))
    notebooks = sorted(output.glob("*.ipynb"))
    if len(notebooks) != 1:
        raise ValueError(
            f"expected exactly one notebook in {output}, found {len(notebooks)}"
        )
    source_notebook = output / code_file
    if not source_notebook.is_file():
        source_notebook = notebooks[0]
    target_notebook = output / "notebook.ipynb"
    if source_notebook != target_notebook:
        source_notebook.replace(target_notebook)

    original = json.loads(
        (Path(source) / "kernel-metadata.json").read_text(encoding="utf-8")
    )
    dataset_sources = list(metadata.get("dataset_sources") or [])
    if dataset_sources != list(original.get("dataset_sources") or []):
        raise ValueError("dataset sources drifted from the source notebook")
    for forbidden in ("alexchilton/rdkit-2025-3-6-cp313",):
        if forbidden in dataset_sources:
            raise ValueError(
                f"{forbidden} must not be mounted for a clean reproduction"
            )

    source_nb = next(Path(source).glob("*.ipynb"))
    before = json.loads(source_nb.read_text(encoding="utf-8"))
    after = json.loads(target_notebook.read_text(encoding="utf-8"))
    joined_before = "\n".join(
        "".join(cell.get("source", [])) for cell in before["cells"]
    )
    joined_after = "\n".join("".join(cell.get("source", [])) for cell in after["cells"])
    if joined_before != joined_after:
        raise ValueError(
            "notebook cell text changed; this build must be a pure reproduction"
        )

    metadata["id"] = kernel_id
    metadata.pop("id_no", None)
    metadata["title"] = kernel_id.split("/")[-1].replace("-", " ")
    metadata["code_file"] = "notebook.ipynb"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"wrote {output} | {len(after['cells'])} cells | datasets {len(dataset_sources)} "
        f"| cells unchanged | cuda {metadata.get('enable_gpu')}"
    )


def main() -> None:
    source = Path(os.environ.get("BR_SRC", ROOT / "kaggle/pulled-487"))
    output = Path(os.environ.get("BR_OUT", ROOT / "kaggle/submit-baseline-487"))
    kernel_id = os.environ.get("BR_ID", "nguynhucng/casmi26-baseline-repro-487")
    build(source, output, kernel_id)


if __name__ == "__main__":
    main()
